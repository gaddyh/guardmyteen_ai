"""Adapter from Newsletter V2 posts to the existing (architecture A) contract.

Architecture A is the current production newsletter analyzer: one decision
per window through ``AnalysisEngine`` and the shared ``Decision`` schema.
To evaluate it against the V2 dataset without changing it, each post is
rendered as one legacy message carrying the same evidence the V2 runtime
sees: original text, caption, media analysis results and link inspection
results (including their statuses). The baseline therefore receives the
same information; only its expressiveness differs (single window decision,
message-ID evidence, no per-post statuses).

No URL is ever fetched: inspection records are rendered as text supplied by
Echo, exactly as the product supplies link descriptions today.
"""
from guardmyteen_ai.contracts import AnalysisRequest, Message
from guardmyteen_ai.newsletter_v2.contracts import NewsletterV2Request, Post, PostLink

LEGACY_CHILD_NAME = "Monitored Child"
_BLOCKING_TEXT = {
    "awaiting_retry": "destination content not yet available; retrieval will be retried",
    "inaccessible_terminal": "destination cannot be inspected; content unavailable",
    "deferred_budget": "inspection deferred; content unavailable",
}


def render_media(ref: str, kind: str, status: str, text: str) -> str:
    if status == "available" and text.strip():
        body = text
    elif status == "pending":
        body = "analysis pending; content not yet available"
    else:
        body = "analysis unavailable; content cannot be evaluated"
    return f"[media ref={ref} kind={kind} status={status}] {body}"


def render_link(link: PostLink) -> list[str]:
    inspection = link.inspection
    lines = [f"[link ref={link.ref} url={link.url} status={inspection.inspection_status}]"]
    if inspection.inspection_status == "fetched_content":
        parts = [
            part for part in (
                inspection.extracted.title.strip(),
                inspection.extracted.description.strip(),
                inspection.extracted.text.strip(),
            ) if part
        ]
        detail = " — ".join(parts) if parts else "no textual content extracted"
        lines.append(
            f"kind={inspection.content_kind}"
            + (f" domain={inspection.destination_domain}" if inspection.destination_domain else "")
            + f" resolved_url={inspection.resolved_url or link.url}: {detail}"
        )
        for item in inspection.media_evidence:
            lines.append(render_media(link.ref, item.kind, item.status, item.text))
    else:
        lines.append(_BLOCKING_TEXT[inspection.inspection_status])
    return lines


def render_post_text(post: Post) -> str:
    lines = []
    if post.original_text.strip():
        lines.append(post.original_text.strip())
    if post.caption is not None and post.caption.strip():
        lines.append(f"caption: {post.caption.strip()}")
    for media in post.media_evidence:
        lines.append(render_media(media.ref, media.kind, media.status, media.text))
    for link in post.links:
        lines.extend(render_link(link))
    return "\n".join(lines)


def to_legacy_request(request: NewsletterV2Request, *,
                      monitored_child_name: str = LEGACY_CHILD_NAME) -> AnalysisRequest:
    """Render posts as chronologically ordered legacy newsletter messages."""
    messages = [
        Message(
            id=post.post_id,
            date=post.published_at[:10],
            time=post.published_at[11:16],
            sender="P1",
            text=render_post_text(post),
        )
        for post in request.posts
    ]
    context = {
        "chat_type": "newsletter",
        "monitored_child_name": monitored_child_name,
        "local_datetime": request.posts[-1].published_at,
    }
    return AnalysisRequest.model_validate({
        "request_id": request.request_id,
        "context": context,
        "previous_messages": [],
        "latest_messages": [m.model_dump() for m in messages],
    })
