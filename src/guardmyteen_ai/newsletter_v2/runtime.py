"""Reusable Newsletter V2 analyzer runtime (architectures B and C).

Shares the OpenAI structured-output provider with the production engine.
Both architectures analyze a batch of posts with batched LLM calls and
independent structured results per post:

- architecture ``b``: one model call per chunk; each post gets its own
  decision, categories, severity, reasoning, evidence and missing evidence.
- architecture ``c``: stage B interprets the available evidence and detects
  harm signals per post; stage C makes the policy decision from that
  interpretation alone.

Contract violations are operational errors (``ProviderError``), never
negative decisions. This runtime performs no URL fetching, caching or
persistence, and is not wired into the production API.
"""
import asyncio
import json
import time

from guardmyteen_ai.providers.openai import Provider, ProviderError
from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.contracts import (
    BatchDecision, BatchInterpretation, NewsletterV2Request, NewsletterV2Response,
    PostResult,
)

ARCHITECTURES = ("b", "c")


def model_input_json(request: NewsletterV2Request) -> str:
    """Model-facing batch envelope; the request id is internal metadata."""
    return json.dumps({"posts": request.model_dump(exclude={"request_id"})["posts"]},
                      ensure_ascii=False)


def stage_c_input_json(request: NewsletterV2Request, interpretations: BatchInterpretation) -> str:
    """Stage C sees post ids, their ref universes and the stage B interpretations only."""
    by_id = {i.post_id: i for i in interpretations.interpretations}
    posts = [
        {
            "post_id": post.post_id,
            "available_evidence_refs": sorted(post.evidence_refs()),
            "interpretation": by_id[post.post_id].model_dump(),
        }
        for post in request.posts
    ]
    return json.dumps({"posts": posts}, ensure_ascii=False)


def _check_refs(post_refs: set[str], refs: list[str], label: str, post_id: str):
    if len(refs) != len(set(refs)):
        raise ProviderError(f"Duplicate {label} refs for post {post_id}")
    if not set(refs) <= post_refs:
        raise ProviderError(f"{label.capitalize()} ref does not belong to post {post_id}")


def validate_results(request: NewsletterV2Request, results: list[PostResult]):
    """Enforce the per-post output contract; violations are operational errors."""
    expected_ids = [post.post_id for post in request.posts]
    actual_ids = [result.post_id for result in results]
    if sorted(actual_ids) != sorted(expected_ids) or len(actual_ids) != len(set(actual_ids)):
        raise ProviderError("Results must cover every supplied post exactly once")
    refs_map = request.refs_by_post()
    for result in results:
        post_id = result.post_id
        post_refs = refs_map[post_id]
        if not result.reasoning.strip():
            raise ProviderError(f"Empty reasoning for post {post_id}")
        _check_refs(post_refs, result.evidence_refs, "evidence", post_id)
        _check_refs(post_refs, result.missing_evidence_refs, "missing evidence", post_id)
        if result.decision_status == "decided":
            if result.parent_should_know is None:
                raise ProviderError(f"Decided post {post_id} without a decision")
            if result.parent_should_know:
                if not result.harm_categories:
                    raise ProviderError(f"Positive post {post_id} without harm categories")
                if result.severity == "none":
                    raise ProviderError(f"Positive post {post_id} without severity")
                if post_id not in result.evidence_refs:
                    raise ProviderError(f"Positive post {post_id} must cite its own ref")
            else:
                if result.harm_categories or result.severity != "none":
                    raise ProviderError(f"Negative post {post_id} cannot carry categories or severity")
                if result.evidence_refs:
                    raise ProviderError(f"Negative post {post_id} must not cite evidence")
        else:
            if result.parent_should_know is not None:
                raise ProviderError(f"Non-decided post {post_id} cannot carry a decision")
            if result.harm_categories or result.severity != "none":
                raise ProviderError(f"Non-decided post {post_id} cannot carry categories or severity")
            if not result.missing_evidence_refs:
                raise ProviderError(f"Non-decided post {post_id} must cite missing evidence")


def validate_interpretations(request: NewsletterV2Request, interpretations: BatchInterpretation):
    expected_ids = [post.post_id for post in request.posts]
    actual = [i.post_id for i in interpretations.interpretations]
    if sorted(actual) != sorted(expected_ids) or len(actual) != len(set(actual)):
        raise ProviderError("Interpretations must cover every supplied post exactly once")
    refs_map = request.refs_by_post()
    for item in interpretations.interpretations:
        post_id = item.post_id
        post_refs = refs_map[post_id]
        if not item.content_summary.strip():
            raise ProviderError(f"Empty content summary for post {post_id}")
        _check_refs(post_refs, item.cited_evidence_refs, "cited evidence", post_id)
        _check_refs(post_refs, item.missing_evidence_refs, "missing evidence", post_id)
        for signal in item.harm_signals:
            if not signal.description.strip():
                raise ProviderError(f"Empty harm signal description for post {post_id}")
            _check_refs(post_refs, signal.evidence_refs, "harm signal evidence", post_id)
        if item.evaluability != "decidable" and not item.missing_evidence_refs:
            raise ProviderError(f"Non-decidable post {post_id} must cite missing evidence")


class NewsletterV2Engine:
    """Batched, independent per-post decisions for a newsletter post window."""

    def __init__(self, provider: Provider, *, architecture: str = "b",
                 max_concurrency: int = 8, timeout: float = 60,
                 max_posts_per_call: int = 25):
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        if max_concurrency < 1 or timeout <= 0 or max_posts_per_call < 1:
            raise ValueError("Concurrency, timeout and posts per call must be positive")
        self.provider = provider
        self.architecture = architecture
        self.limit = asyncio.Semaphore(max_concurrency)
        self.timeout = timeout
        self.max_posts_per_call = max_posts_per_call

    def _chunks(self, request: NewsletterV2Request):
        posts = request.posts
        for start in range(0, len(posts), self.max_posts_per_call):
            yield NewsletterV2Request(request_id=request.request_id,
                                      posts=posts[start:start + self.max_posts_per_call])

    async def _complete(self, *, prompt: str, data: str, decision_type, schema_name: str):
        async with self.limit:
            start = time.monotonic()
            try:
                async with asyncio.timeout(self.timeout):
                    completion = await self.provider.complete_structured(
                        prompt=prompt, data=data,
                        decision_type=decision_type, schema_name=schema_name)
            except TimeoutError:
                raise ProviderError("Analysis deadline exceeded") from None
        return completion, int((time.monotonic() - start) * 1000)

    async def analyze(self, request: NewsletterV2Request) -> NewsletterV2Response:
        start = time.monotonic()
        results: list[PostResult] = []
        call_latencies: list[int] = []
        input_tokens = output_tokens = 0
        calls = 0
        models = set()

        async def record(completion, latency):
            nonlocal calls, input_tokens, output_tokens
            call_latencies.append(latency)
            calls += 1
            input_tokens += completion.input_tokens or 0
            output_tokens += completion.output_tokens or 0
            models.add(completion.model)

        for chunk in self._chunks(request):
            batch_input = model_input_json(chunk)
            if self.architecture == "b":
                completion, latency = await self._complete(
                    prompt=prompts.SINGLE, data=batch_input,
                    decision_type=BatchDecision, schema_name="newsletter_v2_batch")
                await record(completion, latency)
                results.extend(completion.decision.results)
            else:
                stage_b, latency_b = await self._complete(
                    prompt=prompts.STAGE_B, data=batch_input,
                    decision_type=BatchInterpretation, schema_name="newsletter_v2_interpretations")
                await record(stage_b, latency_b)
                validate_interpretations(chunk, stage_b.decision)
                stage_c, latency_c = await self._complete(
                    prompt=prompts.STAGE_C,
                    data=stage_c_input_json(chunk, stage_b.decision),
                    decision_type=BatchDecision, schema_name="newsletter_v2_batch")
                await record(stage_c, latency_c)
                results.extend(stage_c.decision.results)
        validate_results(request, results)
        order = {post.post_id: i for i, post in enumerate(request.posts)}
        ordered = sorted(results, key=lambda r: order[r.post_id])
        return NewsletterV2Response(
            request_id=request.request_id, architecture=self.architecture,
            analyzer_version=(prompts.VERSION_SINGLE if self.architecture == "b"
                              else f"{prompts.VERSION_STAGE_B}+{prompts.VERSION_STAGE_C}"),
            model=",".join(sorted(models)) or "unknown",
            results=ordered, latency_ms=int((time.monotonic() - start) * 1000),
            input_tokens=input_tokens or None, output_tokens=output_tokens or None,
            model_calls=calls, call_latencies_ms=call_latencies,
        )
