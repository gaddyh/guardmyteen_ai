"""Newsletter V2 input/output contracts.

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
"""
from typing import ClassVar, Literal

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
DecisionStatus = Literal["decided", "awaiting_evidence", "unresolved"]

#: Terminal inspection statuses: the destination cannot be evaluated now or later.
TERMINAL_INSPECTION_STATUSES = frozenset({"inaccessible_terminal"})
#: Retrieval states that leave a final decision impossible without the evidence.
BLOCKING_INSPECTION_STATUSES = frozenset(
    {"awaiting_retry", "inaccessible_terminal", "deferred_budget"}
)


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

    def refs_by_post(self) -> dict[str, set[str]]:
        return {post.post_id: set(post.evidence_refs()) for post in self.posts}


class PostResult(Contract):
    """Independent decision for one post (architectures B and C)."""
    post_id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    decision_status: DecisionStatus
    parent_should_know: bool | None
    harm_categories: list[HarmCategory]
    severity: Severity
    reasoning: str = Field(min_length=1)
    evidence_refs: list[str]
    missing_evidence_refs: list[str]


class BatchDecision(Contract):
    results: list[PostResult]


class HarmSignal(Contract):
    category: HarmCategory
    description: str = Field(min_length=1)
    evidence_refs: list[str]


class PostInterpretation(Contract):
    """Stage B output: evidence interpretation and harm detection, no decision."""
    post_id: str = Field(pattern=r"^M[1-9][0-9]{0,3}$")
    content_summary: str = Field(min_length=1)
    harm_signals: list[HarmSignal]
    evaluability: Literal["decidable", "awaiting_evidence", "unresolved"]
    cited_evidence_refs: list[str]
    missing_evidence_refs: list[str]


class BatchInterpretation(Contract):
    interpretations: list[PostInterpretation]


class NewsletterV2Response(Contract):
    request_id: str
    architecture: Literal["b", "c"]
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
