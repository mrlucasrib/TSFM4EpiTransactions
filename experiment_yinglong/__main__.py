import logging
from typing import Iterator

import numpy as np
import torch
from einops import rearrange
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import SampleForecast
from gluonts.model.predictor import RepresentablePredictor
from transformers import AutoModelForCausalLM

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


def _normalize_context(context: list[torch.Tensor], max_length: int = 4096 * 16) -> torch.Tensor:
    context = [torch.nan_to_num(x[-max_length:], nan=torch.nanmean(x[-max_length:])) for x in context]
    length = max(len(x) for x in context)
    padded = []
    for x in context:
        if len(x) >= length:
            padded.append(x[-length:])
        else:
            padded.append(torch.cat((torch.ones(length - x.shape[-1]).to(x.device) * torch.mean(x), x)))
    return torch.stack(padded, dim=0)


class YingLongPredictor(RepresentablePredictor):
    def __init__(self, model_path: str, prediction_length: int, num_samples: int = 20, future_token: int = 4096):
        self.prediction_length = prediction_length
        self.num_samples = num_samples
        self.future_token = future_token
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            f"/models/{model_path}", trust_remote_code=True
        ).to(self.device).bfloat16()
        self.model.eval()

    def model_predict(self, context: list[torch.Tensor]) -> torch.Tensor:
        context = [x.to(self.device) for x in context]
        x = _normalize_context(context)
        future_token = self.future_token
        if future_token < 1000:
            future_token = (self.prediction_length // 32 + 1) * 32
        logits_all, _ = self.model(idx=x.bfloat16(), future_token=future_token)
        logits_all = rearrange(logits_all, '(t b) l c d -> b (l c) d t', t=2)
        logits = logits_all[..., 0] - logits_all[..., 1].flip(dims=[-1])
        samples = rearrange(logits, 'b l c -> b c l').float().contiguous().cpu().detach()[:, :, : self.prediction_length]
        return torch.nan_to_num(samples)

    def predict(self, dataset, batch_size: int = 128, **kwargs) -> Iterator[Forecast]:
        forecast_outputs = []
        metadata = []
        while True:
            try:
                for batch in batcher(dataset, batch_size=batch_size):
                    ctx = [torch.tensor(entry["target"]) for entry in batch]
                    metadata.extend(batch)
                    forecast_outputs.append(self.model_predict(ctx).numpy())
                break
            except torch.cuda.OutOfMemoryError:
                logger.warning("OOM at batch_size %s, reducing to %s", batch_size, batch_size // 2)
                batch_size //= 2
        forecast_outputs = np.concatenate(forecast_outputs)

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
    logger.info("Initializing YingLong experiment")
    parser = get_parser()
    parser.add_argument("--future_token", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args(namespace=Args)

    predictor = YingLongPredictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        future_token=args.future_token,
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
