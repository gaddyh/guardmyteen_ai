"""Installable, provider-independent name-only preprocessing and verification.

Accepts the canonical previous/latest envelope, not raw WAHA payloads. No
network client, logging, disk writes, or implicit forwarding of data.
"""
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import re
import time
from typing import Literal

from guardmyteen_ai.pseudonymization import (
    VERSION, DETECTION_PROMPT, REPAIR_PROMPT, DetectionPlan, MentionLocationError,
    _boundary, _locate, apply_plan, detect_names, repair_names,
)

SAFE_VALIDATION_ERRORS = frozenset({
    "Invalid mention locator",
    "Mention occurrence not found at a supported boundary",
    "Name mention must contain letters",
    "Unknown mention message",
    "Other person requires an entity ID",
    "Would replace the monitored child's configured name",
    "Preserved mention must not have an entity ID",
    "Overlapping or duplicate mentions",
    "Pseudonym pool exhausted; no result produced",
})


def validation_feedback(exc):
    if isinstance(exc, MentionLocationError) and str(exc) in SAFE_VALIDATION_ERRORS:
        return exc.feedback()
    if type(exc) is ValueError and str(exc) in SAFE_VALIDATION_ERRORS:
        return {"reason": str(exc)}
    return None


def known_name_coverage(conversation, plan):
    """Count unclassified boundary-valid occurrences of already detected names.

    These are *candidates*, not confirmed missed names: ordinary homonyms may
    be intentional omissions. Unknown names that never occur in the plan
    cannot be discovered by this check. No surface text leaves this function.
    """
    messages = {m["id"]: m["text"] for section in ("previous_messages", "latest_messages")
                for m in conversation[section]}
    covered = {mid: [] for mid in messages}
    for mention in plan.mentions:
        covered[mention.message_id].append(_locate(messages[mention.message_id], mention))
    names = {m.surface for m in plan.mentions if m.role == "other_person"}
    candidates = set()
    for mid, text in messages.items():
        for name in names:
            for match in re.finditer(re.escape(name), text, re.IGNORECASE):
                start, end = match.span()
                if _boundary(text, start, end) and not any(
                        a <= start and end <= b for a, b in covered[mid]):
                    candidates.add((mid, start, end))
    return tuple(sorted(candidates))


def _validate_envelope(conversation, max_messages, max_chars):
    if not isinstance(conversation, dict) or set(conversation) != {
            "context", "previous_messages", "latest_messages"}:
        raise ValueError("Expected canonical conversation, not raw WAHA batch")
    context = conversation["context"]
    if not isinstance(context, dict) or set(context) - {
            "chat_type", "chat_name", "monitored_child_name", "monitored_child_aliases",
            "local_datetime", "is_saved_contact"}:
        raise ValueError("Unsupported context")
    child = context.get("monitored_child_name")
    if not isinstance(child, str) or not child.strip() or len(child) > 128:
        raise ValueError("Missing monitored child")
    aliases = context.get("monitored_child_aliases")
    if aliases is not None:
        # Optional trusted corroborating evidence for the monitored
        # child's nicknames: bounded, name-shaped strings only.
        if (not isinstance(aliases, list) or len(aliases) > 16 or
                any(not isinstance(a, str) or not a.strip() or len(a) > 128
                    or a == child for a in aliases)):
            raise ValueError("Invalid monitored child aliases")
    if context.get("chat_type") not in ("private", "group", "newsletter"):
        raise ValueError("Unsupported chat type")
    for field_name in ("chat_name", "local_datetime"):
        if field_name in context and context[field_name] is not None and not isinstance(context[field_name], str):
            raise ValueError("Invalid context metadata")
    if context.get("is_saved_contact") is not None and type(context["is_saved_contact"]) is not bool:
        raise ValueError("Invalid saved-contact state")
    messages = []
    for section in ("previous_messages", "latest_messages"):
        if not isinstance(conversation[section], list):
            raise ValueError("Invalid message section")
        messages.extend(conversation[section])
    if not conversation["latest_messages"] or len(messages) > max_messages:
        raise ValueError("Conversation exceeds message bounds")
    ids = set()
    for msg in messages:
        if not isinstance(msg, dict) or set(msg) - {"id", "sender", "text", "date", "time"}:
            raise ValueError("Unsupported message fields")
        mid, sender, value = msg.get("id"), msg.get("sender"), msg.get("text")
        if not isinstance(mid, str) or not re.fullmatch(r"M[1-9][0-9]{0,3}", mid) or mid in ids:
            raise ValueError("Invalid or duplicate message ID")
        ids.add(mid)
        if not isinstance(sender, str) or not (
                sender in ("monitored_child", f"{child} (monitored child)") or
                re.fullmatch(r"P[1-9][0-9]{0,3}", sender)):
            raise ValueError("Sender is not a canonical participant identifier")
        if not isinstance(value, str):
            raise ValueError("Invalid message text")
        if any(not isinstance(msg[k], str) for k in ("date", "time") if k in msg):
            raise ValueError("Invalid message timestamp")
    if len(json.dumps(conversation, ensure_ascii=False)) > max_chars:
        raise ValueError("Conversation exceeds character bound")


@dataclass(frozen=True)
class PseudonymizationRun:
    status: Literal["ready", "review_required", "unresolved"]
    conversation: dict | None = field(default=None, repr=False)
    counts: dict = field(default_factory=dict)
    # Counts/coordinates only, no names. They are candidate gaps, not proof.
    coverage_candidates: tuple[tuple[str, int, int], ...] = ()
    attempts: tuple[dict, ...] = ()
    model: str = ""
    version: str = VERSION
    latency_ms: float = 0
    failure_code: str | None = None
    validation_error: dict | None = None
    # Explicit opt-in for approved evaluation artifacts only, contains names.
    plan: DetectionPlan | None = field(default=None, repr=False)

    @property
    def input_tokens(self):
        return sum(a["input_tokens"] for a in self.attempts) if all(
            a.get("input_tokens") is not None for a in self.attempts) else None

    @property
    def output_tokens(self):
        return sum(a["output_tokens"] for a in self.attempts) if all(
            a.get("output_tokens") is not None for a in self.attempts) else None

    @property
    def calls(self):
        return len(self.attempts)


class NamePseudonymizer:
    """Reusable async preprocessing stage. Never fall back to original input.

    ready = valid plan and no known-name coverage/ambiguity warnings in strict
    mode, not anonymous. review_required may contain a candidate for a human
    review, but must not be treated as clean. unresolved has no conversation.
    Caller owns provider lifecycle and a secret key, and must approve the raw
    text data boundary. Use an opaque per-block scope; no cross-batch identity
    stability is promised.
    """
    def __init__(self, provider, *, model: str, key: bytes, repair_attempts=2,
                 timeout_seconds=90, max_concurrency=4, max_messages=70,
                 max_chars=1_500_000, strict_coverage=True):
        if not model or not isinstance(key, bytes) or len(key) < 16:
            raise ValueError("Model and secret key are required")
        if not 0 <= repair_attempts <= 3 or min(timeout_seconds,max_concurrency,max_messages,max_chars) <= 0:
            raise ValueError("Invalid pseudonymizer resource limits")
        self.provider, self.model, self.key = provider, model, key
        self.repair_attempts, self.timeout_seconds = repair_attempts, timeout_seconds
        self.max_messages, self.max_chars, self.strict_coverage = max_messages,max_chars,strict_coverage
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def pseudonymize(self, conversation, *, scope: str, include_plan=False):
        start = time.monotonic()
        attempts = []
        plan = None
        feedback = None

        def result(status, *, output=None, counts=None, gaps=(), failure=None):
            return PseudonymizationRun(status=status, conversation=output, counts=counts or {},
                coverage_candidates=gaps, attempts=tuple(attempts), model=self.model,
                latency_ms=(time.monotonic()-start)*1000, failure_code=failure,
                validation_error=feedback, plan=plan if include_plan else None)
        try:
            _validate_envelope(conversation,self.max_messages,self.max_chars)
            if not isinstance(scope,str) or not scope.strip():
                raise ValueError("Invalid scope")
        except (ValueError,TypeError,KeyError):
            return result("unresolved",failure="invalid_input")
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with self.semaphore:
                    for attempt in range(self.repair_attempts+1):
                        telemetry = {"repair": attempt>0, "input_tokens":None, "output_tokens":None}
                        attempts.append(telemetry)
                        try:
                            if attempt == 0:
                                completion = await detect_names(self.provider,conversation,model=self.model)
                            else:
                                completion = await repair_names(self.provider,conversation,model=self.model,
                                                               rejected_plan=plan,feedback=feedback)
                                telemetry["repair_prompt_sha256"] = hashlib.sha256(REPAIR_PROMPT.encode()).hexdigest()
                            plan=completion.decision
                            telemetry.update(model=completion.model,input_tokens=completion.input_tokens,
                                             output_tokens=completion.output_tokens)
                        except Exception as exc:
                            telemetry["error"]=type(exc).__name__
                            return result("unresolved",failure=type(exc).__name__)
                        try:
                            output,counts=apply_plan(conversation,plan,key=self.key,scope=scope)
                            gaps=known_name_coverage(conversation,plan)
                            feedback=None
                            status=("review_required" if self.strict_coverage and
                                    (gaps or counts["ambiguous"]) else "ready")
                            return result(status,output=output,counts=counts,gaps=gaps)
                        except (ValueError,TypeError,KeyError) as exc:
                            feedback=validation_feedback(exc)
                            if feedback is not None:
                                telemetry["validation_feedback"]=feedback
                            if feedback is None or attempt == self.repair_attempts:
                                return result("unresolved",failure=type(exc).__name__)
        except TimeoutError:
            return result("unresolved",failure="deadline_exceeded")
        return result("unresolved",failure="unexpected_state")
