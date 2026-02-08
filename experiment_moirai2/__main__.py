import logging
from typing import Iterator

import numpy as np
import torch
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast
from gluonts.model.predictor import RepresentablePredictor
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


def _device(name: str = "auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class Moirai2Predictor(RepresentablePredictor):
    def __init__(
        self,
        model_path: str,
        prediction_length: int,
        context_length: int,
        target_dim: int,
        past_feat_dynamic_real_dim: int,
        batch_size: int = 512,
        quantile_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        device: str = "auto",
    ):
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.target_dim = target_dim
        self.past_feat_dynamic_real_dim = past_feat_dynamic_real_dim
        self.batch_size = batch_size
        self.quantile_levels = quantile_levels
        self.model = Moirai2Forecast(
            module=Moirai2Module.from_pretrained(f"/models/{model_path}"),
            prediction_length=prediction_length,
            context_length=context_length,
            target_dim=target_dim,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=past_feat_dynamic_real_dim,
        ).to(_device(device))

    def predict(self, dataset, batch_size: int | None = None, **kwargs) -> Iterator[Forecast]:
        batch_size = batch_size or self.batch_size
        forecast_quantiles = []
        metadata = []
        while True:
            try:
                logger.info("Predicting with batch_size=%s", batch_size)
                for batch in batcher(dataset, batch_size=batch_size):
                    past_target = [entry["target"] for entry in batch]
                    metadata.extend(batch)
                    forecasts = self.model.predict(past_target)
                    forecast_quantiles.append(forecasts)
                break
            except torch.cuda.OutOfMemoryError:
                logger.warning("OOM at batch_size %s, reducing to %s", batch_size, batch_size // 2)
                batch_size //= 2
        forecast_quantiles = np.concatenate(forecast_quantiles)

        forecasts: list[Forecast] = []
        for item, ts in zip(forecast_quantiles, metadata):
            forecasts.append(
                QuantileForecast(
                    item_id=ts.get("item_id"),
                    forecast_arrays=item,
                    start_date=ts["start"] + len(ts["target"]),
                    forecast_keys=list(map(str, self.quantile_levels)),
                )
            )
        return iter(forecasts)


def main():
    logger.info("Initializing Moirai2 experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--context_length", type=int, default=4000)
    args = parser.parse_args(namespace=Args)

    predictor = Moirai2Predictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length or args.context_length,
        target_dim=1,
        past_feat_dynamic_real_dim=0,
        batch_size=args.batch_size,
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
    main()
