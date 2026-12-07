"""Tracing with OpenTelemetry, exported to Langfuse.

One question is one trace: a root span "ask" with two child spans, "retrieve" and "generation"
(generation/answer.py creates them). Each span has a start and end time, so Langfuse shows how
long each step took, and attributes such as the model, tokens and cost.

The code uses only the OpenTelemetry API and SDK, not Langfuse's own SDK: Langfuse is one
backend that accepts OTLP over HTTP. Another backend needs another endpoint, not other code.

Without Langfuse keys, configure_tracing does nothing and the spans go nowhere: the
OpenTelemetry API then hands out spans that record nothing, at almost no cost.
"""

import base64
import logging
from dataclasses import dataclass

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from docs_copilot.config import Settings
from docs_copilot.logging_setup import log_event

logger = logging.getLogger(__name__)

SERVICE_NAME = "docs-copilot"

# Langfuse's OTLP endpoint for traces, below its host (docs: integrations/native/opentelemetry).
LANGFUSE_TRACES_PATH = "/api/public/otel/v1/traces"
# Without this header Langfuse may show the data up to 10 minutes later.
LANGFUSE_INGESTION_VERSION = "4"

EXPORT_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class OtlpExport:
    """Where the spans go and with which headers."""

    endpoint: str
    headers: dict[str, str]


def langfuse_export(settings: Settings) -> OtlpExport | None:
    """The OTLP endpoint and headers for Langfuse, or None when its keys are not set."""
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    # HTTP Basic auth: base64 of "public_key:secret_key".
    keys = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key.get_secret_value()}"
    token = base64.b64encode(keys.encode()).decode()
    return OtlpExport(
        endpoint=settings.langfuse_host.rstrip("/") + LANGFUSE_TRACES_PATH,
        headers={
            "Authorization": f"Basic {token}",
            "x-langfuse-ingestion-version": LANGFUSE_INGESTION_VERSION,
        },
    )


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Send spans to Langfuse, once per process at startup. Returns the provider to shut down
    at the end (shutdown_tracing), or None when tracing is off.

    BatchSpanProcessor collects finished spans and sends them from a background thread, so a
    request does not wait for Langfuse; spans still waiting are sent by shutdown_tracing.
    """
    export = langfuse_export(settings)
    if export is None:
        log_event(logger, "tracing.off", reason="LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY unset")
        return None
    exporter = OTLPSpanExporter(
        endpoint=export.endpoint, headers=export.headers, timeout=EXPORT_TIMEOUT_SECONDS
    )
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    log_event(logger, "tracing.on", host=settings.langfuse_host)
    return provider


def shutdown_tracing(provider: TracerProvider | None) -> None:
    """Send the spans still waiting and stop the background thread."""
    if provider is not None:
        provider.shutdown()
