import logging
from typing import Iterator

import numpy as np
import torch
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import SampleForecast
from gluonts.model.predictor import RepresentablePredictor
from gluonts.transform import LastValueImputation
from transformers import AutoModelForCausalLM, set_seed

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class SundialPredictor(RepresentablePredictor):
    def __init__(
        self,
        model_path: str,
        num_samples: int,
        prediction_length: int,
        device_map: str,
        batch_size: int = 128,
    ):
        set_seed(1)
        self.device = device_map
        self.model = AutoModelForCausalLM.from_pretrained(
            f"/models/{model_path}", trust_remote_code=True
        )
        self.prediction_length = prediction_length
        self.num_samples = num_samples
        self.batch_size = batch_size

    @staticmethod
    def _left_pad_and_stack(tensors):
        max_len = max(len(c) for c in tensors)
        padded = []
        for c in tensors:
            padding = torch.full((max_len - len(c),), fill_value=torch.nan, device=c.device)
            padded.append(torch.concat((padding, c), dim=-1))
        return torch.stack(padded)

    def _prepare_context(self, context: list[torch.Tensor]) -> torch.Tensor:
        batch_x = self._left_pad_and_stack(context)
        if torch.isnan(batch_x).any():
            batch_x_np = np.array(batch_x)
            imputed_rows = [LastValueImputation()(row) for row in batch_x_np]
            batch_x = torch.tensor(np.vstack(imputed_rows))
        if batch_x.ndim == 1:
            batch_x = batch_x.unsqueeze(0)
        return batch_x

    def predict(self, dataset, batch_size: int | None = None, **kwargs) -> Iterator[Forecast]:
        batch_size = batch_size or self.batch_size
        forecasts_out = []
        metadata = []
        for batch in batcher(dataset, batch_size=batch_size):
            context = [torch.tensor(entry["target"]) for entry in batch]
            metadata.extend(batch)
            batch_x = self._prepare_context(context).to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = self.model.generate(
                    batch_x,
                    max_new_tokens=self.prediction_length,
                    revin=True,
                    num_samples=self.num_samples,
                )
            forecasts_out.append(outputs.detach().cpu().numpy())
        forecast_outputs = np.concatenate(forecasts_out)

        forecasts: list[Forecast] = []
        for item, ts in zip(forecast_outputs, metadata):
            forecasts.append(
                SampleForecast(
                    samples=item,
                    start_date=ts["start"] + len(ts["target"]),
                    item_id=ts.get("item_id"),
                )
            )
        return iter(forecasts)


def main():
    logger.info("Initializing Sundial experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args(namespace=Args)

    predictor = SundialPredictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        device_map="cuda:0",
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
