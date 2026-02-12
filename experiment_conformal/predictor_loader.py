from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable


def _normalize_module_name(name: str) -> str:
    normalized = name.strip()
    if normalized.startswith("experiment_"):
        normalized = normalized[len("experiment_") :]
    return normalized


@dataclass(frozen=True)
class PredictorBuildArgs:
    model_name: str
    model_path: str
    prediction_length: int
    context_length: int
    num_samples: int
    batch_size: int
    frequency: str
    patch_size: str
    predict_batches_jointly: bool
    mode: str
    use_kv_cache: bool
    future_token: int
    confidence_level: float
    calibration_ratio: float
    gamma: float


def build_predictor(module_name: str, args: PredictorBuildArgs):
    name = _normalize_module_name(module_name)
    builders: dict[str, Callable[[PredictorBuildArgs], object]] = {
        "baseline": _build_baseline,
        "chronos": _build_chronos,
        "chronos2": _build_chronos2,
        "flowstate": _build_flowstate,
        "kairos": _build_kairos,
        "lagllama": _build_lagllama,
        "moirai": _build_moirai,
        "moirai2": _build_moirai2,
        "sundial": _build_sundial,
        "tabpfn_ts": _build_tabpfn_ts,
        "timecopilot": _build_timecopilot,
        "timesfm": _build_timesfm,
        "timesfm_v2": _build_timesfm_v2,
        "timesfm2p5": _build_timesfm2p5,
        "tirex": _build_tirex,
        "toto": _build_toto,
        "ttms": _build_ttms,
        "yinglong": _build_yinglong,
    }
    if name not in builders:
        available = ", ".join(sorted(builders.keys()))
        raise ValueError(f"Unknown predictor module '{module_name}'. Available: {available}")
    return builders[name](args)


def _build_baseline(args: PredictorBuildArgs):
    from gluonts.ext.statsforecast import (
        AutoARIMAPredictor,
        AutoETSPredictor,
        AutoThetaPredictor,
        NaivePredictor,
        SeasonalNaivePredictor,
    )
    from gluonts.time_feature import get_seasonality

    season_length = get_seasonality("M")
    matching_models = {
        "naive": NaivePredictor,
        "seasonal_naive": SeasonalNaivePredictor,
        "auto_arima": AutoARIMAPredictor,
        "auto_ets": AutoETSPredictor,
        "auto_theta": AutoThetaPredictor,
    }
    selected_model = matching_models.get(args.model_name)
    if selected_model is None:
        raise ValueError(f"Unknown baseline model_name: {args.model_name}")
    predictor_args = {
        "prediction_length": args.prediction_length,
        "quantile_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    }
    if args.model_name != "naive":
        predictor_args["season_length"] = season_length
    if args.model_name == "auto_ets":
        predictor_args["model"] = "AZN"
    predictor = selected_model(**predictor_args)
    logging.info("Predictor: %s", selected_model.__name__, extra={"args": predictor_args, "predictor": predictor})
    return predictor


def _build_chronos(args: PredictorBuildArgs):
    from experiment_chronos.__main__ import ChronosPredictor

    return ChronosPredictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        device_map="cuda:0",
    )


def _build_chronos2(args: PredictorBuildArgs):
    from experiment_chronos2.__main__ import Chronos2Predictor

    return Chronos2Predictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        batch_size=args.batch_size,
        predict_batches_jointly=args.predict_batches_jointly,
        device_map="cuda:0",
    )


def _build_flowstate(args: PredictorBuildArgs):
    from experiment_flowstate.__main__ import FlowStatePredictorFactory

    return FlowStatePredictorFactory.build(
        model_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
        n_ch=1,
        freq=args.frequency,
        batch_size=args.batch_size,
        domain=None,
        no_daily=False,
    )


def _build_kairos(args: PredictorBuildArgs):
    from experiment_kairos.__main__ import KairosPredictor

    return KairosPredictor(
        model_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
    )


def _build_lagllama(args: PredictorBuildArgs):
    import importlib
    import torch

    lag_llama = importlib.import_module("lag_llama.gluon.estimator")
    LagLlamaEstimator = lag_llama.LagLlamaEstimator

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    estimator_args = ckpt["hyper_parameters"]["model_kwargs"]
    rope_scaling_arguments = {
        "type": "linear",
        "factor": max(
            1.0,
            (args.context_length + args.prediction_length)
            / estimator_args["context_length"],
        ),
    }
    estimator = LagLlamaEstimator(
        ckpt_path=args.model_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        input_size=estimator_args["input_size"],
        n_layer=estimator_args["n_layer"],
        n_embd_per_head=estimator_args["n_embd_per_head"],
        n_head=estimator_args["n_head"],
        scaling=estimator_args["scaling"],
        time_feat=estimator_args["time_feat"],
        batch_size=1,
        num_parallel_samples=args.num_samples,
        device=device,
        rope_scaling=rope_scaling_arguments,
    )
    lightning_module = estimator.create_lightning_module()
    transformation = estimator.create_transformation()
    return estimator.create_predictor(transformation, lightning_module)


def _build_moirai(args: PredictorBuildArgs):
    import importlib

    moirai = importlib.import_module("uni2ts.model.moirai")
    moirai_moe = importlib.import_module("uni2ts.model.moirai_moe")
    MoiraiForecast = moirai.MoiraiForecast
    MoiraiModule = moirai.MoiraiModule
    MoiraiMoEForecast = moirai_moe.MoiraiMoEForecast
    MoiraiMoEModule = moirai_moe.MoiraiMoEModule

    if args.model_name.startswith("moirai-moe"):
        model = MoiraiMoEForecast(
            module=MoiraiMoEModule.from_pretrained(f"/models/{args.model_path}"),
            prediction_length=args.prediction_length,
            context_length=args.context_length,
            patch_size=8 if args.patch_size == "auto" else int(args.patch_size),
            num_samples=args.num_samples,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
    elif args.model_name.startswith("moirai"):
        model = MoiraiForecast(
            module=MoiraiModule.from_pretrained(f"/models/{args.model_path}"),
            prediction_length=args.prediction_length,
            context_length=args.context_length,
            patch_size=args.patch_size,
            num_samples=args.num_samples,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
    else:
        raise ValueError(f"Model {args.model_name} not supported in moirai builder")
    return model.create_predictor(batch_size=args.batch_size)


def _build_moirai2(args: PredictorBuildArgs):
    from experiment_moirai2.__main__ import Moirai2Predictor

    return Moirai2Predictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        target_dim=1,
        past_feat_dynamic_real_dim=0,
        batch_size=args.batch_size,
    )


def _build_sundial(args: PredictorBuildArgs):
    from experiment_sundial.__main__ import SundialPredictor

    return SundialPredictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        device_map="cuda:0",
        batch_size=args.batch_size,
    )


def _build_tabpfn_ts(args: PredictorBuildArgs):
    from experiment_tabpfn_ts.__main__ import TabPFNGluonTSPredictor, TabPFNMode

    return TabPFNGluonTSPredictor(
        prediction_length=args.prediction_length,
        freq=args.frequency,
        tabpfn_mode=TabPFNMode.LOCAL,
    )


def _build_timecopilot(args: PredictorBuildArgs):
    from experiment_timecopilot.__main__ import TimeCopilotPredictor

    return TimeCopilotPredictor(batch_size=args.batch_size)


def _build_timesfm(args: PredictorBuildArgs):
    import importlib

    timesfm = importlib.import_module("timesfm")
    from experiment_timesfm.__main__ import TimesFmPredictor

    if args.model_path.startswith("timesfm-1.0"):
        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu",
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                context_len=128,
                horizon_len=32,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                path="/models/timesfm-1.0/checkpoints/",
            ),
        )
    elif args.model_path.startswith("timesfm-2.0"):
        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu",
                per_core_batch_size=32,
                horizon_len=128,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                path="/models/timesfm-2.0/checkpoints",
            ),
        )
    else:
        raise ValueError(f"Unsupported model path: {args.model_path}")
    return TimesFmPredictor(
        tfm=tfm,
        prediction_length=args.prediction_length,
        ds_freq=args.frequency,
    )


def _build_timesfm_v2(args: PredictorBuildArgs):
    from experiment_timesfm_v2.__main__ import TimesFmPredictor, _build_tfm

    tfm = _build_tfm(args.model_path)
    return TimesFmPredictor(
        tfm=tfm,
        prediction_length=args.prediction_length,
        ds_freq=args.frequency,
    )


def _build_timesfm2p5(args: PredictorBuildArgs):
    from experiment_timesfm2p5.__main__ import TimesFm2p5Predictor, build_tfm

    tfm = build_tfm(args.model_path)
    return TimesFm2p5Predictor(tfm=tfm, prediction_length=args.prediction_length)


def _build_tirex(args: PredictorBuildArgs):
    from experiment_tirex.__main__ import TiRexGluonTSPredictor

    return TiRexGluonTSPredictor(
        model_id=args.model_path,
        prediction_length=args.prediction_length,
        freq=args.frequency,
    )


def _build_toto(args: PredictorBuildArgs):
    from experiment_toto.__main__ import TotoGluonTSPredictor

    return TotoGluonTSPredictor(
        checkpoint_path=f"/models/{args.model_path}",
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        mode=args.mode,
        num_samples=args.num_samples,
        use_kv_cache=args.use_kv_cache,
    )


def _build_ttms(args: PredictorBuildArgs):
    from experiment_ttms.ttm_gluonts_predictor import TTMGluonTSPredictor

    return TTMGluonTSPredictor(
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        model_path=f"/models/{args.model_path}",
    )


def _build_yinglong(args: PredictorBuildArgs):
    from experiment_yinglong.__main__ import YingLongPredictor

    return YingLongPredictor(
        model_path=args.model_path,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        future_token=args.future_token,
    )
