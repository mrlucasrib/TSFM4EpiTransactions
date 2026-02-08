import logging
from typing import Iterator

import numpy as np
import timesfm
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast
from gluonts.model.predictor import RepresentablePredictor
from tqdm.auto import tqdm

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TimesFmPredictor(RepresentablePredictor):
    def __init__(
        self,
        tfm: timesfm.TimesFm,
        prediction_length: int,
        ds_freq: str,
        *args,
        **kwargs,
    ):
        self.tfm = tfm
        self.prediction_length = prediction_length
        if self.prediction_length > self.tfm.horizon_len:
            self.tfm.horizon_len = (
                (self.prediction_length + self.tfm.output_patch_len - 1)
                // self.tfm.output_patch_len
            ) * self.tfm.output_patch_len
            logger.info("Jitting for new prediction length.")
        self.freq = timesfm.freq_map(ds_freq)

    def predict(self, dataset, batch_size: int = 256, **kwargs) -> Iterator[Forecast]:
        forecast_outputs = []
        metadata = []
        for batch in tqdm(batcher(dataset, batch_size=batch_size)):
            context = []
            for entry in batch:
                arr = np.array(entry["target"])
                context.append(arr)
                metadata.append(entry)
            freqs = [self.freq] * len(context)
            _, full_preds = self.tfm.forecast(context, freqs, normalize=True)
            full_preds = full_preds[:, 0 : self.prediction_length, 1:]
            forecast_outputs.append(full_preds.transpose((0, 2, 1)))
        forecast_outputs = np.concatenate(forecast_outputs)

        forecasts: list[Forecast] = []
        for item, ts in zip(forecast_outputs, metadata):
            forecasts.append(
                QuantileForecast(
                    forecast_arrays=item,
                    forecast_keys=list(map(str, self.tfm.quantiles)),
                    start_date=ts["start"] + len(ts["target"]),
                    item_id=ts.get("item_id"),
                )
            )
        return iter(forecasts)


def _build_tfm(model_path: str):
    if model_path.startswith("timesfm-2.0"):
        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu",
                per_core_batch_size=32,
                horizon_len=128,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(path=f"/models/{model_path}/checkpoints"),
        )
    else:
        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu",
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                context_len=128,
                horizon_len=32,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(path=f"/models/{model_path}/checkpoints"),
        )
    return tfm


def main():
    logger.info("Initializing TimesFM v2 experiment")
    parser = get_parser()
    args = parser.parse_args(namespace=Args)

    tfm = _build_tfm(args.model_path)
    predictor = TimesFmPredictor(
        tfm=tfm,
        prediction_length=args.prediction_length,
        ds_freq=args.frequency,
    )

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
    logger.setLevel(logging.INFO)
    main()
