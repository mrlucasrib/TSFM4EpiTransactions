import logging
from typing import Iterator

from gluonts.model import Forecast
from gluonts.model.predictor import RepresentablePredictor
from timecopilot.gift_eval.gluonts_predictor import GluonTSPredictor
from timecopilot.models.ensembles.median import MedianEnsemble
from timecopilot.models.foundation.chronos import Chronos
from timecopilot.models.foundation.timesfm import TimesFM
from timecopilot.models.foundation.tirex import TiRex

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TimeCopilotPredictor(RepresentablePredictor):
    def __init__(self, batch_size: int = 64):
        ensemble = MedianEnsemble(
            models=[
                Chronos(repo_id="amazon/chronos-2", batch_size=batch_size),
                TimesFM(repo_id="google/timesfm-2.5-200m-pytorch", batch_size=batch_size),
                TiRex(batch_size=batch_size),
            ],
            alias="TimeCopilot",
        )
        self.delegate = GluonTSPredictor(
            forecaster=ensemble,
            max_length=4096,
            batch_size=1024,
        )

    def predict(self, dataset, batch_size: int = 256, **kwargs) -> Iterator[Forecast]:
        return self.delegate.predict(dataset, batch_size=batch_size, **kwargs)


def main():
    logger.info("Initializing TimeCopilot experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args(namespace=Args)

    predictor = TimeCopilotPredictor(batch_size=args.batch_size)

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
