import logging

from tsfm_public import FlowStateForPrediction
from notebooks.hfdemo.flowstate.gift_wrapper import FlowState_Gift_Wrapper

from utils_exp import Args, MLExperimentFacade, get_parser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__package__)


class FlowStatePredictorFactory:
    @staticmethod
    def build(model_path: str, prediction_length: int, n_ch: int, freq: str, batch_size: int, domain: str, no_daily: bool):
        flowstate = FlowStateForPrediction.from_pretrained(model_path)
        cfg = flowstate.config
        cfg.min_context = 0
        cfg.device = "cuda"
        return FlowState_Gift_Wrapper(
            flowstate,
            pred_length=prediction_length,
            n_ch=n_ch,
            batch_size=batch_size,
            f=freq,
            device="cuda",
            domain=domain,
            no_daily=no_daily,
        )


def main():
    logger.info("Initializing FlowState experiment")
    parser = get_parser()
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args(namespace=Args)

    # FlowState_Gift_Wrapper already implements GluonTS predictor interface
    predictor = FlowStatePredictorFactory.build(
        model_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
        n_ch=1,
        freq=args.frequency,
        batch_size=args.batch_size,
        domain=None,
        no_daily=False,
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
