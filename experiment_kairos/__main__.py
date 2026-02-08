import logging
from typing import Iterator

import numpy as np
import torch
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import SampleForecast
from gluonts.model.predictor import RepresentablePredictor
from Kairos.tsfm.model.kairos import AutoModel
from tqdm.auto import tqdm

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


def _pad_or_truncate(sequence, max_length: int = 2048, pad_value: float = np.nan):
    seq_np = np.array(sequence)
    current_length = len(seq_np)
    if current_length < max_length:
        padding_size = max_length - current_length
        return np.pad(seq_np, (padding_size, 0), "constant", constant_values=pad_value)
    return seq_np[-max_length:]


class KairosPredictor(RepresentablePredictor):
    def __init__(self, model_path: str, prediction_length: int):
        self.prediction_length = prediction_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.model.to(self.device)

    def predict(self, dataset, batch_size: int = 128, **kwargs) -> Iterator[Forecast]:
        self.model.eval()
        forecast_outputs = []
        metadata = []
        while True:
            try:
                with torch.no_grad():
                    for batch in tqdm(batcher(dataset, batch_size=batch_size)):
                        context = [torch.tensor(_pad_or_truncate(entry["target"], max_length=2048)) for entry in batch]
                        metadata.extend(batch)
                        forecast_outputs.append(
                            self.model(
                                past_target=torch.stack(context).to(self.device),
                                prediction_length=self.prediction_length,
                                generation=True,
                                infer_is_positive=True,
                                force_flip_invariance=True,
                            )["prediction_outputs"].detach().cpu().numpy()
                        )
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
    logger.info("Initializing Kairos experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args(namespace=Args)

    predictor = KairosPredictor(
        model_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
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
