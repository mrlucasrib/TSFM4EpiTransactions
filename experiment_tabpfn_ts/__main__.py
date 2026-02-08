import logging
from typing import Iterator

from gluonts.model import Forecast
from gluonts.model.predictor import RepresentablePredictor
from tabpfn_ts_wrapper import TabPFNTSPredictor, TabPFNMode

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class TabPFNGluonTSPredictor(RepresentablePredictor):
    def __init__(self, prediction_length: int, freq: str, tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL):
        self.prediction_length = prediction_length
        self.freq = freq
        self.mode = tabpfn_mode
        self._delegate = TabPFNTSPredictor(
            ds_prediction_length=prediction_length,
            ds_freq=freq,
            tabpfn_mode=tabpfn_mode,
            context_length=4096,
        )

    def predict(self, dataset, batch_size: int = 256, **kwargs) -> Iterator[Forecast]:
        return self._delegate.predict(dataset, batch_size=batch_size, **kwargs)


def main():
    logger.info("Initializing TabPFN-TS experiment")
    parser = get_parser()
    args = parser.parse_args(namespace=Args)

    predictor = TabPFNGluonTSPredictor(
        prediction_length=args.prediction_length,
        freq=args.frequency,
        tabpfn_mode=TabPFNMode.LOCAL,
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
