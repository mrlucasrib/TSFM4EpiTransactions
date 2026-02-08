import logging
from typing import Iterator

from gluonts.model import Forecast
from gluonts.model.predictor import RepresentablePredictor
from inference.gluonts_predictor import TotoPredictor
from model.toto import Toto

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TotoGluonTSPredictor(RepresentablePredictor):
    def __init__(
        self,
        checkpoint_path: str,
        prediction_length: int,
        context_length: int,
        mode: str = "forecast",
        num_samples: int = 128,
        use_kv_cache: bool = True,
    ):
        self.model = Toto.load_from_checkpoint(checkpoint_path)
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.mode = mode
        self.num_samples = num_samples
        self.use_kv_cache = use_kv_cache
        self.predictor = TotoPredictor.create_for_eval(
            model=self.model,
            prediction_length=prediction_length,
            context_length=context_length,
            mode=mode,
            samples_per_batch=num_samples,
        )

    def predict(self, dataset, batch_size: int = 16, **kwargs) -> Iterator[Forecast]:
        return self.predictor.predict(
            dataset,
            use_kv_cache=self.use_kv_cache,
            num_samples=self.num_samples,
        )


def main():
    logger.info("Initializing ToTo experiment")
    parser = get_parser()
    parser.add_argument("--context_length", type=int, default=4096)
    parser.add_argument("--mode", type=str, default="forecast")
    parser.add_argument("--use_kv_cache", action="store_true")
    args = parser.parse_args(namespace=Args)

    predictor = TotoGluonTSPredictor(
        checkpoint_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        mode=args.mode,
        num_samples=args.num_samples,
        use_kv_cache=args.use_kv_cache,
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
