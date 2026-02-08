import logging
from typing import Iterator

import numpy as np
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast
from gluonts.model.predictor import RepresentablePredictor
from timesfm import configs
from timesfm.timesfm_2p5 import timesfm_2p5_torch
from tqdm.auto import tqdm

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TimesFm2p5Predictor(RepresentablePredictor):
    def __init__(self, tfm, prediction_length: int):
        self.tfm = tfm
        self.prediction_length = prediction_length
        self.quantiles = list(np.arange(1, 10) / 10.0)

    def predict(self, dataset, batch_size: int = 128, **kwargs) -> Iterator[Forecast]:
        forecast_outputs = []
        metadata = []
        for batch in tqdm(batcher(dataset, batch_size=batch_size)):
            context = []
            max_context = 0
            for entry in batch:
                arr = np.array(entry["target"])
                if max_context < arr.shape[0]:
                    max_context = arr.shape[0]
                context.append(arr)
                metadata.append(entry)
            max_context = ((max_context + self.tfm.model.p - 1) // self.tfm.model.p) * self.tfm.model.p
            self.tfm.compile(
                forecast_config=configs.ForecastConfig(
                    max_context=min(15360, max_context),
                    max_horizon=1024,
                    infer_is_positive=True,
                    use_continuous_quantile_head=True,
                    fix_quantile_crossing=True,
                    force_flip_invariance=True,
                    return_backcast=False,
                    normalize_inputs=True,
                    per_core_batch_size=128,
                )
            )
            _, full_preds = self.tfm.forecast(horizon=self.prediction_length, inputs=context)
            full_preds = full_preds[:, 0 : self.prediction_length, 1:]
            forecast_outputs.append(full_preds.transpose((0, 2, 1)))
        forecast_outputs = np.concatenate(forecast_outputs)

        forecasts: list[Forecast] = []
        for item, ts in zip(forecast_outputs, metadata):
            forecasts.append(
                QuantileForecast(
                    forecast_arrays=item,
                    forecast_keys=list(map(str, self.quantiles)),
                    start_date=ts["start"] + len(ts["target"]),
                    item_id=ts.get("item_id"),
                )
            )
        return iter(forecasts)


def build_tfm(model_path: str):
    tfm = timesfm_2p5_torch.TimesFM_2p5_200M_torch()
    tfm.load_checkpoint(checkpoint_path=f"/models/{model_path}")
    return tfm


def main():
    logger.info("Initializing TimesFM 2.5 experiment")
    parser = get_parser()
    args = parser.parse_args(namespace=Args)

    tfm = build_tfm(args.model_path)
    predictor = TimesFm2p5Predictor(tfm=tfm, prediction_length=args.prediction_length)

    exp = MLExperimentFacade(
        experiment_name=args.experiment_name,
        artifacts_path=args.artifacts_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        frequency=args.frequency,
    )

    exp.run_experiment(
        model_name=args.model_name,
        dataset_path=args.data_path,
        predictor=predictor,
        num_samples=args.num_samples,
        save_predictions=args.save_predictions,
    )


if __name__ == "__main__":
    main()
