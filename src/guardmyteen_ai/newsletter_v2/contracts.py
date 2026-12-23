"""Newsletter V2 input/output contracts (v0.2).

Newsletter posts are independent broadcast items, not conversations. Unlike
the private/group channels there is no sender roster and no identity
pseudonymization: Echo supplies original text, captions, media analysis
results and link inspection results as-is. GuardMyTeen never fetches URLs;
``LinkInspection`` records are supplied by Echo and are the only external
evidence this runtime consumes.

Every piece of evidence carries a stable reference the analyzer must cite:
- the post itself: ``M1`` (post id)
- a link inspection: ``M1:L1``
- a media analysis result: ``M1:MEDIA1``

v0.2 separates the current parent-notification decision from evidence
availability. The model returns a decision for every post; evidence
availability (``evidence_status``, ``missing_evidence_refs``,
``retry_recommended``) is derived deterministically from the supplied
retrieval states so pending evidence is never silently marked complete. A
no-alert decision therefore never discards pending evidence, and every post
with pending evidence stays eligible for reevaluation when new evidence
arrives (the product re-runs the analysis; this runtime holds no state).
"""
from typing import Literal

from pydantic import Field, model_validator

from guardmyteen_ai.contracts import Contract

InspectionStatus = Literal[
    "fetched_content", "awaiting_retry", "inaccessible_terminal", "deferred_budget"
]
ContentKind = Literal["webpage", "image", "video", "audio", "document", "unknown"]
MediaKind = Literal["image_description", "video_description", "audio_transcription"]
MediaStatus = Literal["available", "pending", "unavailable"]
HarmCategory = Literal[
    "sexual_content", "self_harm", "dangerous_challenge", "extreme_violence",
    "drug_solicitation", "gambling", "scam",
]
Severity = Literal["none", "low", "moderate", "high"]
EvidenceStatus = Literal["sufficient", "pending", "unavailable"]

#: Retrieval states that leave evidence missing but recoverable.
PENDING_INSPECTION_STATUSES = frozenset({"awaiting_retry", "deferred_budget"})
#: Retrieval states that leave evidence terminally missing.
UNAVAILABLE_INSPECTION_STATUSES = frozenset({"inaccessible_terminal"})


class ExtractedContent(Contract):
    title: str = ""
    description: str = ""
    text: str = ""


class InspectionMediaEvidence(Contract):
    kind: MediaKind
    text: str
    status: MediaStatus


class LinkInspection(Contract):
    """Echo-supplied stage-A result for one link; never fetched here."""
    inspection_status: InspectionStatus
    content_kind: ContentKind = "unknown"
    destination_domain: str | None = None
    resolved_url: str | None = None
    extracted: ExtractedContent = Field(default_factory=ExtractedContent)
    media_evidence: list[InspectionMediaEvidence] = Field(default_factory=list)
    retryable: bool = False


class PostLink(Contract):
    ref: str = Field(pattern=r"^M[1-9][0-9]{0,3}:L[1-9][0-9]{0,3}$")
    url: str = Field(min_length=1)
    inspection: LinkInspection


class MediaEvidence(Contract):
    ref: str = Field(pattern=r"^M[1-9][0-9]{0,3}:MEDIA[1-9][0-9]{0,3}$")
    kind: MediaKind
    status: MediaStatus
    text: str = ""


class Post(Contract):
    post_id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    published_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
    original_text: str = Field(default="", max_length=20000)
    caption: str | None = Field(default=None, max_length=20000)
    media_evidence: list[MediaEvidence] = Field(default_factory=list, max_length=10)
    links: list[PostLink] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def validate_refs(self):
        refs = [link.ref for link in self.links] + [m.ref for m in self.media_evidence]
        if len(refs) != len(set(refs)):
            raise ValueError("Evidence refs must be unique within a post")
        for ref in refs:
            if not ref.startswith(self.post_id + ":"):
                raise ValueError(f"Evidence ref {ref} does not belong to post {self.post_id}")
        if self.original_text == "" and self.caption is None and not self.media_evidence and not self.links:
            raise ValueError("A post must carry at least one of text, caption, media or links")
        return self

    def evidence_refs(self) -> list[str]:
        return [self.post_id] + [link.ref for link in self.links] + [m.ref for m in self.media_evidence]


class NewsletterV2Request(Contract):
    request_id: str = Field(min_length=1, max_length=128)
    posts: list[Post] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_posts(self):
        ids = [post.post_id for post in self.posts]
        if len(ids) != len(set(ids)):
            raise ValueError("Post IDs must be unique within a batch")
        return self


def evidence_state(post: Post) -> tuple[EvidenceStatus, list[str]]:
    """Derive evidence availability from the supplied retrieval states.

    Deterministic by design: pending retrieval is never marked complete
    merely because a notification decision was made, and a post with any
    recoverable missing evidence stays retryable. Missing refs list every
    uninspected link/media ref; the status summarizes recoverability.
    """
    pending: list[str] = []
    unavailable: list[str] = []
    for link in post.links:
        status = link.inspection.inspection_status
        if status in PENDING_INSPECTION_STATUSES:
            pending.append(link.ref)
        elif status in UNAVAILABLE_INSPECTION_STATUSES:
            unavailable.append(link.ref)
        elif status == "fetched_content":
            for item in link.inspection.media_evidence:
                if item.status == "pending":
                    pending.append(link.ref)
                elif item.status == "unavailable":
                    unavailable.append(link.ref)
    for media in post.media_evidence:
        if media.status == "pending":
            pending.append(media.ref)
        elif media.status == "unavailable":
            unavailable.append(media.ref)
    missing = sorted(set(pending) | set(unavailable))
    if pending:
        return "pending", missing
    if unavailable:
        return "unavailable", missing
    return "sufficient", []


def available_evidence_refs(post: Post) -> set[str]:
    """Refs whose content was actually supplied and may justify an alert."""
    refs = {post.post_id}
    for link in post.links:
        if link.inspection.inspection_status == "fetched_content" and not any(
            item.status in ("pending", "unavailable")
            for item in link.inspection.media_evidence
        ):
            refs.add(link.ref)
    for media in post.media_evidence:
        if media.status == "available":
            refs.add(media.ref)
    return refs


class PostDecision(Contract):
    """Model output for one post: the current notification decision only."""
    post_id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    parent_should_know: bool
    harm_categories: list[HarmCategory]
    severity: Severity
    reasoning: str = Field(min_length=1)
    evidence_refs: list[str]


class BatchDecision(Contract):
    results: list[PostDecision]


class PostResult(Contract):
    """Per-post result: model decision plus derived evidence availability."""
    post_id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    parent_should_know: bool
    harm_categories: list[HarmCategory]
    severity: Severity
    reasoning: str = Field(min_length=1)
    evidence_refs: list[str]
    evidence_status: EvidenceStatus
    missing_evidence_refs: list[str]
    retry_recommended: bool

    @model_validator(mode="after")
    def validate_result(self):
        if self.retry_recommended != (self.evidence_status == "pending"):
            raise ValueError("retry_recommended must track pending evidence")
        if self.evidence_status == "sufficient" and self.missing_evidence_refs:
            raise ValueError("sufficient evidence cannot carry missing refs")
        if self.evidence_status != "sufficient" and not self.missing_evidence_refs:
            raise ValueError("missing evidence must be cited")
        return self


class NewsletterV2Response(Contract):
    request_id: str
    analyzer_version: str
    model: str
    results: list[PostResult]
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    model_calls: int = Field(ge=1)
    call_latencies_ms: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_results(self):
        ids = [r.post_id for r in self.results]
        if len(ids) != len(set(ids)):
            raise ValueError("Result post IDs must be unique")
        return self
