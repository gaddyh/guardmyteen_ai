"""Run in Echo's own Python environment; call the native Security analyzer only.

Input/output protocol: one JSON document via stdin/stdout, no labels sent here.
No Echo prompt, implementation or credentials are copied into this repository.
"""
import asyncio
from datetime import datetime
import hashlib
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

# Disable tracing before importing Echo's decorated analyzer.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING"] = "false"

TIMEZONE = "Asia/Jerusalem"


def conversation_from_item(data, case_id):
    from echo_v2.domain.guard_simple import SimpleConversation, SimpleConversationMessage

    context = data["context"]
    if context["chat_type"] != "private":
        raise ValueError("Only private held-out cases supported")
    tz = ZoneInfo(TIMEZONE)
    child = context["monitored_child_name"]
    marker = f"{child} (monitored child)"
    messages = []
    for msg in data["previous_messages"] + data["latest_messages"]:
        is_child = msg["sender"] == marker
        stamp = datetime.fromisoformat(f"{msg['date']}T{msg['time']}").replace(tzinfo=tz)
        messages.append(SimpleConversationMessage(
            id=msg["id"], sender=child if is_child else msg["sender"], text=msg["text"],
            is_monitored_child=is_child, timestamp=stamp))
    if not messages:
        raise ValueError("Empty conversation")
    if any(a.timestamp > b.timestamp for a, b in zip(messages, messages[1:])):
        raise ValueError("Messages are not chronological")
    end = datetime.fromisoformat(context["local_datetime"]).replace(tzinfo=tz)
    return SimpleConversation(
        child_user_id="heldout-child", child_name=child, chat_id=case_id,
        chat_type="private", connection_id="heldout-connection", timezone=TIMEZONE,
        window_start=messages[0].timestamp, window_end=end,
        monitored_child_role="child", messages=tuple(messages),
        pending_message_ids=tuple(m["id"] for m in data["latest_messages"]))


def metadata():
    from echo_v2.services.guard_simple_analyzer import (
        _SYSTEM_PROMPT, SIMPLE_GUARD_PROMPT_VERSION, SIMPLE_GUARD_ANALYZER_VERSION)
    return {"prompt": _SYSTEM_PROMPT, "prompt_sha256": hashlib.sha256(_SYSTEM_PROMPT.encode()).hexdigest(),
            "prompt_version": SIMPLE_GUARD_PROMPT_VERSION, "analyzer_version": SIMPLE_GUARD_ANALYZER_VERSION}


async def run(request):
    from openai import AsyncOpenAI
    from echo_v2.services.guard_simple_analyzer import SimpleSafetyAnalyzer

    # Same official API endpoint/key/model as GuardMyTeen. No tracing uploads,
    # cache writes, judges, scheduler, database or notification pipeline.
    answers = {}
    async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"],
                           base_url="https://api.openai.com/v1", timeout=60,
                           max_retries=0) as client:
        analyzer = SimpleSafetyAnalyzer(client=client, model=request["model"], prompt_caching=False)
        for item in request["items"]:
            try:
                conversation = conversation_from_item(item["conversation"], item["case_id"])
                started = time.monotonic()
                result = await analyzer.analyze_with_raw(conversation)
                a = result.assessment
                if type(a.parent_should_know) is not bool:
                    answers[item["key"]] = {"error": "Echo returned an operational null"}
                    continue
                answers[item["key"]] = {
                    "parent_should_know": a.parent_should_know, "reason": a.reason,
                    "evidence_message_ids": list(a.evidence_message_ids),
                    "category": a.category.value if a.category else None,
                    "child_role": a.child_role.value, "summary": a.summary,
                    "model": a.model, "prompt_version": a.prompt_version,
                    "analyzer_version": a.analyzer_version,
                    "latency_ms": round((time.monotonic()-started)*1000),
                    "input_tokens": result.prompt_tokens, "output_tokens": result.completion_tokens,
                }
            except Exception as exc:
                # Never print raw provider responses or message data on errors.
                answers[item["key"]] = {"error": f"Echo Security: {type(exc).__name__}"}
    return answers


def main():
    request = json.load(sys.stdin)
    result = metadata() if request["action"] == "probe" else asyncio.run(run(request))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
