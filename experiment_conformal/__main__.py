import logging
from pathlib import Path

from gluonts.model.predictor import Predictor

from experiment_conformal.conformal_facade import ConformalExperimentFacade
from experiment_conformal.predictor_loader import PredictorBuildArgs, build_predictor
from utils_exp import Args, get_parser

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def _load_predictor(args: Args) -> Predictor:
    build_args = PredictorBuildArgs(
        model_name=args.model_name,
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        frequency=args.frequency,
        patch_size=args.patch_size,
        predict_batches_jointly=args.predict_batches_jointly,
        mode=args.mode,
        use_kv_cache=args.use_kv_cache,
        future_token=args.future_token,
        alpha=args.alpha,
        calibration_ratio=args.calibration_ratio,
        gamma=args.gamma,
    )
    return build_predictor(args.predictor_module, build_args)


def main() -> None:
    parser = get_parser()
    parser.add_argument(
        "--predictor_module",
        type=str,
        default=None,
        help="Experiment module name (e.g., experiment_chronos, experiment_moirai)",
    )
    parser.add_argument(
        "--calibration_ratio",
        type=float,
        default=0.3,
        help="Fraction of data for conformal calibration",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Miscoverage level (alpha) for conformal intervals",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.05,
        help="Adaptive conformal learning rate",
    )
    parser.add_argument(
        "--save_checkpoints",
        action="store_true",
        help="Save pickle checkpoints with flattened arrays",
    )
    parser.add_argument(
        "--patch_size",
        type=str,
        default="auto",
        help="Patch size for Moirai models",
    )
    parser.add_argument(
        "--predict_batches_jointly",
        action="store_true",
        help="Chronos-2 option to predict batches jointly",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="forecast",
        help="ToTo predictor mode",
    )
    parser.add_argument(
        "--use_kv_cache",
        action="store_true",
        help="ToTo predictor use key-value cache",
    )
    parser.add_argument(
        "--future_token",
        type=int,
        default=4096,
        help="YingLong predictor future token length",
    )
    args = parser.parse_args(namespace=Args)

    predictor = _load_predictor(args)
    facade = ConformalExperimentFacade(
        experiment_name=args.experiment_name,
        artifacts_path=args.artifacts_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        frequency=args.frequency,
        calibration_ratio=args.calibration_ratio,
        alpha=args.alpha,
        gamma=args.gamma,
    )

    dataset = facade.get_data(args.data_path, frequency=args.frequency)

    facade.run_experiment(
        model_name=args.model_name,
        dataset=dataset,
        predictor=predictor,
        num_samples=args.num_samples,
        save_predictions=args.save_predictions,
        save_checkpoints=args.save_checkpoints,
    )


if __name__ == "__main__":
    main()
