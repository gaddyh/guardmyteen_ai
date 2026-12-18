import asyncio
import json
import logging
import time
from guardmyteen_ai.analyzers import private, group, newsletter
from guardmyteen_ai.contracts import AnalysisRequest, AnalysisResponse
from guardmyteen_ai.providers.openai import Provider, ProviderError

logger = logging.getLogger(__name__)
ANALYZERS = {"private": private, "group": group, "newsletter": newsletter}
def model_input_json(request: AnalysisRequest) -> str:
    """Keep the agreed model-facing envelope; render a name plus identity marker."""
    data = request.model_dump(exclude={"request_id"})
    if request.context.chat_type != "private":
        data["context"].pop("is_saved_contact", None)
    for section in ("previous_messages", "latest_messages"):
        for message in data[section]:
            if message["sender"] == "monitored_child":
                message["sender"] = f"{request.context.monitored_child_name} (monitored child)"
    return json.dumps(data, ensure_ascii=False)


class AnalysisEngine:
    def __init__(self, provider: Provider, *, max_concurrency: int = 8, timeout: float = 60):
        if max_concurrency < 1 or timeout <= 0:
            raise ValueError("Concurrency and timeout must be positive")
        self.provider = provider
        self.limit = asyncio.Semaphore(max_concurrency)
        self.timeout = timeout

    async def analyze(self, request: AnalysisRequest, *, prompt: str | None = None) -> AnalysisResponse:
        channel = request.context.chat_type
        analyzer = ANALYZERS[channel]
        start = time.monotonic()
        try:
            async with asyncio.timeout(self.timeout):
                async with self.limit:
                    result = await self.provider.complete(
                        prompt=analyzer.PROMPT if prompt is None else prompt,
                        data=model_input_json(request),
                    )
        except TimeoutError:
            raise ProviderError("Analysis deadline exceeded") from None
        decision = result.decision
        ids = decision.evidence_message_ids
        latest = {m.id for m in request.latest_messages}
        allowed = latest | {m.id for m in request.previous_messages}
        if (
            not decision.reason.strip()
            or len(ids) != len(set(ids))
            or not set(ids) <= allowed
            or (decision.parent_should_know and not (set(ids) & latest))
        ):
            raise ProviderError("Decision violates channel or evidence contract")

        response = AnalysisResponse(
            request_id=request.request_id, channel=channel,
            analyzer_version=analyzer.VERSION, model=result.model,
            decision=decision, latency_ms=int((time.monotonic() - start) * 1000),
            input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        )
        # Intentionally exclude raw messages, reason, evidence and identifiers.
        logger.info("analysis channel=%s version=%s model=%s latency_ms=%s input_tokens=%s output_tokens=%s",
                    response.channel, response.analyzer_version, response.model,
                    response.latency_ms, response.input_tokens, response.output_tokens)
        return response
