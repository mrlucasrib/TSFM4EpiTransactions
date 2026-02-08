import logging
from typing import Iterator

from gluonts.model import Forecast
from gluonts.model.predictor import RepresentablePredictor
from tirex_ts.gluonts import TiRexPredictor

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TiRexGluonTSPredictor(RepresentablePredictor):
    def __init__(self, model_id: str, prediction_length: int, freq: str = "M"):
        self.delegate = TiRexPredictor(model_id=model_id, prediction_length=prediction_length, freq=freq)

    def predict(self, dataset, batch_size: int = 256, **kwargs) -> Iterator[Forecast]:
        return self.delegate.predict(dataset, batch_size=batch_size, **kwargs)


def main():
    logger.info("Initializing TiRex experiment")
    parser = get_parser()
    args = parser.parse_args(namespace=Args)

    predictor = TiRexGluonTSPredictor(
        model_id=args.model_path,
        prediction_length=args.prediction_length,
        freq=args.frequency,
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
