"""Reusable Newsletter V2 analyzer runtime (architecture B, approved).

One model per batch with independent structured decisions per post:
each post gets its own notification decision, harm categories, severity,
reasoning and evidence refs. Evidence availability (status, missing refs,
retry recommendation) is derived deterministically from the supplied
retrieval states, so pending evidence is never silently marked complete and
every post with pending evidence stays eligible for reevaluation.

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
    BatchDecision, NewsletterV2Request, NewsletterV2Response, Post, PostResult,
    available_evidence_refs, evidence_state,
)

CONTRACT_PREFIX = "Contract violation:"


def model_input_json(request: NewsletterV2Request) -> str:
    """Model-facing batch envelope; the request id is internal metadata."""
    return json.dumps({"posts": request.model_dump(exclude={"request_id"})["posts"]},
                      ensure_ascii=False)


def _check_refs(post: Post, refs: list[str], label: str):
    if len(refs) != len(set(refs)):
        raise ProviderError(f"{CONTRACT_PREFIX} duplicate {label} refs for post {post.post_id}")
    available = available_evidence_refs(post)
    if not set(refs) <= available:
        raise ProviderError(
            f"{CONTRACT_PREFIX} {label} ref for post {post.post_id} was not supplied as available evidence")


def result_for_post(post: Post, decision) -> PostResult:
    """Attach the derived evidence availability to a model decision."""
    status, missing = evidence_state(post)
    return PostResult(
        post_id=decision.post_id,
        parent_should_know=decision.parent_should_know,
        harm_categories=decision.harm_categories,
        severity=decision.severity,
        reasoning=decision.reasoning,
        evidence_refs=decision.evidence_refs,
        evidence_status=status,
        missing_evidence_refs=missing,
        retry_recommended=status == "pending",
    )


def validate_decisions(request: NewsletterV2Request, decisions) -> list[PostResult]:
    """Enforce the per-post output contract; violations are operational errors."""
    expected_ids = [post.post_id for post in request.posts]
    actual_ids = [decision.post_id for decision in decisions]
    if sorted(actual_ids) != sorted(expected_ids) or len(actual_ids) != len(set(actual_ids)):
        raise ProviderError(f"{CONTRACT_PREFIX} results must cover every supplied post exactly once")
    by_id = {post.post_id: post for post in request.posts}
    results = []
    for decision in decisions:
        post = by_id[decision.post_id]
        if not decision.reasoning.strip():
            raise ProviderError(f"{CONTRACT_PREFIX} empty reasoning for post {post.post_id}")
        _check_refs(post, decision.evidence_refs, "evidence")
        if decision.parent_should_know:
            if not decision.harm_categories:
                raise ProviderError(f"{CONTRACT_PREFIX} alerted post {post.post_id} without harm categories")
            if decision.severity == "none":
                raise ProviderError(f"{CONTRACT_PREFIX} alerted post {post.post_id} without severity")
            if post.post_id not in decision.evidence_refs:
                raise ProviderError(f"{CONTRACT_PREFIX} alerted post {post.post_id} must cite its own ref")
        elif decision.harm_categories or decision.severity != "none" or decision.evidence_refs:
            raise ProviderError(
                f"{CONTRACT_PREFIX} non-alerted post {post.post_id} cannot carry categories, severity or evidence")
        results.append(result_for_post(post, decision))
    order = {post.post_id: i for i, post in enumerate(request.posts)}
    return sorted(results, key=lambda r: order[r.post_id])


class NewsletterV2Engine:
    """Batched, independent per-post decisions for a newsletter post window."""

    def __init__(self, provider: Provider, *,
                 max_concurrency: int = 8, timeout: float = 60,
                 max_posts_per_call: int = 25):
        if max_concurrency < 1 or timeout <= 0 or max_posts_per_call < 1:
            raise ValueError("Concurrency, timeout and posts per call must be positive")
        self.provider = provider
        self.limit = asyncio.Semaphore(max_concurrency)
        self.timeout = timeout
        self.max_posts_per_call = max_posts_per_call

    def _chunks(self, request: NewsletterV2Request):
        posts = request.posts
        for start in range(0, len(posts), self.max_posts_per_call):
            yield NewsletterV2Request(request_id=request.request_id,
                                      posts=posts[start:start + self.max_posts_per_call])

    async def _complete(self, *, prompt: str, data: str):
        async with self.limit:
            start = time.monotonic()
            try:
                async with asyncio.timeout(self.timeout):
                    completion = await self.provider.complete_structured(
                        prompt=prompt, data=data,
                        decision_type=BatchDecision, schema_name="newsletter_v2_batch")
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
        for chunk in self._chunks(request):
            completion, latency = await self._complete(
                prompt=prompts.SINGLE, data=model_input_json(chunk))
            call_latencies.append(latency)
            calls += 1
            input_tokens += completion.input_tokens or 0
            output_tokens += completion.output_tokens or 0
            models.add(completion.model)
            results.extend(validate_decisions(chunk, completion.decision.results))
        order = {post.post_id: i for i, post in enumerate(request.posts)}
        ordered = sorted(results, key=lambda r: order[r.post_id])
        return NewsletterV2Response(
            request_id=request.request_id,
            analyzer_version=prompts.VERSION_SINGLE,
            model=",".join(sorted(models)) or "unknown",
            results=ordered, latency_ms=int((time.monotonic() - start) * 1000),
            input_tokens=input_tokens or None, output_tokens=output_tokens or None,
            model_calls=calls, call_latencies_ms=call_latencies,
        )
