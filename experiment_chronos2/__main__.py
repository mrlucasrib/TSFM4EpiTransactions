import logging
from typing import Iterator, List

import numpy as np
import torch
from chronos import BaseChronosPipeline, Chronos2Pipeline
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast
from gluonts.model.predictor import RepresentablePredictor

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class Chronos2Predictor(RepresentablePredictor):
    def __init__(
        self,
        model_path: str,
        prediction_length: int,
        batch_size: int,
        quantile_levels: List[float] | None = None,
        predict_batches_jointly: bool = False,
        *args,
        **kwargs,
    ):
        self.pipeline = BaseChronosPipeline.from_pretrained(
            f"/models/{model_path}", *args, **kwargs
        )
        assert isinstance(
            self.pipeline, Chronos2Pipeline
        ), "Chronos2Predictor expects a Chronos-2 checkpoint"
        self.prediction_length = prediction_length
        self.batch_size = batch_size
        self.quantile_levels = (
            quantile_levels
            if quantile_levels is not None
            else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        self.predict_batches_jointly = predict_batches_jointly

    def _pack(self, items):
        for item in items:
            yield {"target": item["target"]}

    def predict(self, dataset, batch_size: int | None = None, **kwargs) -> Iterator[Forecast]:
        pipeline = self.pipeline
        model_batch_size = batch_size or self.batch_size
        predict_batches_jointly = self.predict_batches_jointly

        forecast_outputs = []
        metadata = []
        input_data = list(self._pack(dataset))
        is_univariate = input_data[0]["target"].ndim == 1

        while True:
            try:
                quantiles, _ = pipeline.predict_quantiles(
                    inputs=input_data,
                    prediction_length=self.prediction_length,
                    batch_size=model_batch_size,
                    quantile_levels=self.quantile_levels,
                    predict_batches_jointly=predict_batches_jointly,
                )
                quantiles = torch.stack(quantiles)
                quantiles = quantiles.permute(0, 3, 2, 1).cpu().numpy()
                if is_univariate:
                    quantiles = quantiles.squeeze(-1)
                forecast_outputs.append(quantiles)
                break
            except torch.cuda.OutOfMemoryError:
                logger.error(
                    "OutOfMemoryError at model_batch_size %s, reducing to %s",
                    model_batch_size,
                    model_batch_size // 2,
                )
                model_batch_size //= 2

        forecast_outputs = np.concatenate(forecast_outputs, axis=0)
        forecasts: list[Forecast] = []
        for item, ts in zip(forecast_outputs, dataset):
            forecasts.append(
                QuantileForecast(
                    forecast_arrays=item,
                    forecast_keys=list(map(str, self.quantile_levels)),
                    start_date=ts["start"] + len(ts["target"]),
                    item_id=ts.get("item_id"),
                )
            )
        return iter(forecasts)


def main():
    logger.info("Initializing Chronos-2 experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--predict_batches_jointly", action="store_true")
    args = parser.parse_args(namespace=Args)

    predictor = Chronos2Predictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        batch_size=args.batch_size,
        predict_batches_jointly=args.predict_batches_jointly,
        device_map="cuda:0",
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
