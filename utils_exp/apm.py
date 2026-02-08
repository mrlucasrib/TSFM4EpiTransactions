from __future__ import annotations

import contextlib
import logging
import os
from functools import lru_cache

try:
    import elasticapm
    from elasticapm import Client, capture_span
except Exception:  # pragma: no cover - optional dependency
    elasticapm = None
    Client = None
    capture_span = None

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_apm_client() -> Client | None:
    if elasticapm is None:
        logger.info("Elastic APM not installed; instrumentation disabled.")
        return None

    server_url = os.getenv("ELASTIC_APM_SERVER_URL") or os.getenv(
        "ELASTIC_APM_SERVER_URLS"
    )
    if not server_url:
        logger.info("Elastic APM server URL not set; instrumentation disabled.")
        return None

    service_name = os.getenv("ELASTIC_APM_SERVICE_NAME", "tsfm-experiments")
    environment = os.getenv("ELASTIC_APM_ENVIRONMENT")
    secret_token = os.getenv("ELASTIC_APM_SECRET_TOKEN")
    api_key = os.getenv("ELASTIC_APM_API_KEY")

    params = {
        "SERVICE_NAME": service_name,
        "SERVER_URL": server_url,
    }
    if environment:
        params["ENVIRONMENT"] = environment
    if secret_token:
        params["SECRET_TOKEN"] = secret_token
    if api_key:
        params["API_KEY"] = api_key
    if service_name:
        params["SERVICE_NAME"] = service_name
    client = Client(**params)
    elasticapm.set_client(client)
    elasticapm.instrument()
    logger.info("Elastic APM initialized for service: %s", service_name)
    return client


def apm_begin_transaction(name: str, transaction_type: str = "model_run") -> None:
    client = get_apm_client()
    if client is None:
        return
    client.begin_transaction(transaction_type)
    try:
        elasticapm.set_transaction_name(name, override=True)
    except Exception:
        logger.debug("Failed to set Elastic APM transaction name", exc_info=True)


def apm_end_transaction(name: str, result: str = "success") -> None:
    client = get_apm_client()
    if client is None:
        return
    client.end_transaction(name, result)


def apm_capture_exception() -> None:
    client = get_apm_client()
    if client is None:
        return
    elasticapm.capture_exception()


def apm_capture_message(message: str, level: str = "warning") -> None:
    client = get_apm_client()
    if client is None:
        return
    elasticapm.capture_message(message, level=level)


def apm_labels(**labels: str | int | float | bool | None) -> None:
    client = get_apm_client()
    if client is None:
        return
    elasticapm.label(**labels)


def apm_span(name: str, span_type: str = "custom", labels: dict | None = None):
    client = get_apm_client()
    if client is None or capture_span is None:
        return contextlib.nullcontext()
    return capture_span(name, span_type=span_type, labels=labels or {})