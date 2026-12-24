"""Experimental text-only WAHA batch replay. No Echo DB or network by default.

Wire contract mirrored from Echo /internal/waha/batch and GOWS parse_envelope.
This is a single-writer SQLite integration harness, not the Echo ingestion code.
Only synthetic/scrubbed fixtures may be used with --live.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from zoneinfo import ZoneInfo

from guardmyteen_ai.identity_pseudonymizer import (
    ChatIdentityRegistry, IdentityMention, IdentityPlan, IdentityRun,
    IdentityPseudonymizer, apply_identity_plan,
)

KEY = b"waha-replay-only-not-a-production-key"
ZONE = ZoneInfo("Asia/Jerusalem")
DEFAULT = Path("datasets/private/waha_identity_replay_v1.json")


def decode_batch(batch):
    """Validate required Echo wire fields and project GOWS text only."""
    if not isinstance(batch.get("batch_id"), str) or not batch["batch_id"]:
        raise ValueError("invalid batch_id")
    if type(batch.get("sent_at")) not in (int, float):
        raise ValueError("invalid sent_at")
    if batch.get("bytes") is not None and type(batch["bytes"]) is not int:
        raise ValueError("invalid bytes")
    if not isinstance(batch.get("messages"), list):
        raise ValueError("invalid messages")
    decoded = []
    for raw in batch["messages"]:
        for field in ("session", "id", "jid", "data", "sha256", "timestamp"):
            if not isinstance(raw.get(field), str) or not raw[field]:
                raise ValueError("invalid wire string")
        if hashlib.sha256(raw["data"].encode("utf-8")).hexdigest() != raw["sha256"].lower():
            raise ValueError("sha256 mismatch")
        if any(type(raw.get(k)) is not int or raw[k] not in (0, 1)
               for k in ("from_me", "is_real")):
            raise ValueError("invalid wire flag")
        if type(raw.get("seq")) is not int or type(raw.get("first_seen_at")) not in (int, float):
            raise ValueError("invalid wire sequence")
        timestamp = datetime.fromisoformat(raw["timestamp"])
        if timestamp.tzinfo is None:
            raise ValueError("missing timezone")
        envelope = json.loads(raw["data"])
        info, content = envelope["Info"], envelope["Message"]
        if (info["Chat"] != raw["jid"] or type(info.get("IsFromMe")) is not bool
                or info["IsFromMe"] != bool(raw["from_me"])):
            raise ValueError("inconsistent envelope identity")
        if not raw["jid"].endswith("@g.us") or info.get("IsGroup") is not True:
            raise ValueError("text group replay only")
        text = content.get("conversation")
        if not isinstance(text, str) or not text:
            text = content.get("extendedTextMessage", {}).get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("unsupported non-text message")
        if envelope.get("SourceWebMsg"):
            raise ValueError("history sync not covered by this experiment")
        if not raw["from_me"] and not info.get("Sender"):
            raise ValueError("missing sender identity")
        if info.get("PushName") is not None and not isinstance(info["PushName"], str):
            raise ValueError("invalid display name")
        decoded.append(dict(raw, sender=info.get("Sender"), alias=info.get("PushName"),
                            text=text, epoch=timestamp.timestamp()))
    return decoded


class HeldBatch(Exception):
    pass


class ReplayStore:
    """File-backed test stand-in for registry/message atomic persistence.

    Alias state contains plaintext synthetic names: production needs a trusted
    roster or protected alias store, not this SQLite schema.
    """
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS state(
                scope TEXT PRIMARY KEY, registry TEXT NOT NULL, roster TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages(
                session TEXT NOT NULL, message_id TEXT NOT NULL, sha TEXT NOT NULL,
                scope TEXT NOT NULL, epoch REAL NOT NULL, sender TEXT NOT NULL,
                child INTEGER NOT NULL, text TEXT NOT NULL,
                PRIMARY KEY(session,message_id)
            );
        """)

    def close(self):
        self.db.close()

    def snapshot(self):
        return [tuple(r) for r in self.db.execute("SELECT * FROM state ORDER BY scope")], [
            tuple(r) for r in self.db.execute("SELECT * FROM messages ORDER BY session,message_id")]

    def analyzer_payload(self, scope, child_name, day):
        """Mirror Echo build_conversation_payload (without exposure enrichment)."""
        rows = self.db.execute("SELECT * FROM messages WHERE scope=? ORDER BY epoch, message_id",
                               (scope,)).fetchall()
        entries = []
        for r in rows:
            if datetime.fromtimestamp(r["epoch"], ZONE).date() != day:
                continue
            entry = {"id": r["message_id"], "sender": child_name if r["child"] else r["sender"]}
            if r["child"]:
                entry["is_monitored_child"] = True
            entry["text"] = r["text"]
            entries.append(entry)
        return {"context": {"monitored_child": child_name, "chat_type": "group",
                            "timezone": ZONE.key}, "messages": entries[-50:]}

    async def ingest(self, batch, sessions, detector, *, fail_before_commit=False):
        decoded = decode_batch(batch)
        scopes = defaultdict(list)
        duplicates, seen = 0, {}
        for raw in decoded:
            key = raw["session"], raw["id"]
            prior = seen.get(key)
            if prior is None:
                row = self.db.execute("SELECT sha FROM messages WHERE session=? AND message_id=?",
                                      key).fetchone()
                prior = row["sha"] if row else None
            if prior is not None:
                if prior != raw["sha256"]:
                    raise HeldBatch("revision conflict: no overwrite")
                duplicates += 1
                continue
            seen[key] = raw["sha256"]
            identity = sessions[raw["session"]]
            scope = json.dumps([identity["child_key"], raw["jid"]], separators=(",", ":"))
            scopes[scope].append(raw)
        staged, processed, windows, calls = [], [], [], 0
        for scope, messages in scopes.items():
            # Stable chat lifetime scope, not a day/period bucket.
            state = self.db.execute("SELECT * FROM state WHERE scope=?", (scope,)).fetchone()
            registry = ChatIdentityRegistry(key=KEY, scope=scope,
                state=json.loads(state["registry"]) if state else None)
            roster = json.loads(state["roster"]) if state else {}
            child_name = sessions[messages[0]["session"]]["child_name"]
            messages.sort(key=lambda m: (m["epoch"], m["seq"], m["id"]))
            if len(messages) > 40:
                raise HeldBatch("replay supports at most 40 new messages per chat")
            latest = []
            for m in messages:
                if m["from_me"]:
                    sender = f"{child_name} (monitored child)"
                else:
                    sender = registry.participant_id(m["sender"])
                    aliases = roster.setdefault(sender, [])
                    if m["alias"] and m["alias"] not in aliases:
                        aliases.append(m["alias"])
                latest.append({"sender": sender, "text": m["text"]})
            # Already pseudonymized context only, never replay raw historical names.
            earliest = messages[0]["epoch"]
            day = datetime.fromtimestamp(earliest, ZONE).date()
            if any(datetime.fromtimestamp(m["epoch"], ZONE).date()!=day for m in messages):
                raise HeldBatch("cross-day input must be split")
            history = self.db.execute(
                "SELECT * FROM messages WHERE scope=? AND epoch<=? ORDER BY epoch DESC,message_id DESC LIMIT 10",
                (scope, earliest)).fetchall()
            history = [r for r in reversed(history)
                       if datetime.fromtimestamp(r["epoch"], ZONE).date() == day]
            previous = [{"sender": r["sender"], "text": r["text"]} for r in history]
            for i, m in enumerate(previous+latest,1):
                m["id"] = f"M{i}"
            conversation = {"context": {"chat_type": "group", "monitored_child_name": child_name},
                            "previous_messages": previous, "latest_messages": latest}
            result = await detector.pseudonymize(conversation, roster=roster, registry=registry)
            calls += result.calls
            if result.status != "ready" or result.conversation is None or result.registry_state is None:
                raise HeldBatch(f"detector {result.status}; no commit")
            transformed = result.conversation
            if transformed["previous_messages"] != previous or transformed["context"] != conversation["context"]:
                raise HeldBatch("immutable context changed")
            if len(transformed["latest_messages"]) != len(messages):
                raise HeldBatch("message count changed")
            for raw, original, out in zip(messages,latest,transformed["latest_messages"],strict=True):
                if out["sender"] != original["sender"] or out["id"] != original["id"]:
                    raise HeldBatch("sender or message ID changed")
                processed.append((raw["session"],raw["id"],raw["sha256"],scope,raw["epoch"],
                                  out["sender"],raw["from_me"],out["text"]))
            staged.append((scope,json.dumps(result.registry_state),json.dumps(roster,ensure_ascii=False)))
            windows.append({"scope":scope,"context_count":len(previous),"latest_count":len(latest)})
        # Single-writer harness; in production use a per-chat lock/CAS + transaction.
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO state VALUES (?,?,?)",staged)
            self.db.executemany("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?)",processed)
            if fail_before_commit:
                raise HeldBatch("injected transaction failure")
        return {"inserted":len(processed),"duplicates":duplicates,"calls":calls,"windows":windows}


class ReferenceDetector:
    """Gold plans only—does not assess the live model's semantic accuracy."""
    def __init__(self, fixture):
        self.plans = {}
        for batch in fixture["batches"]:
            for m in decode_batch(batch):
                expected = fixture["expected"][m["id"]]
                key = expected["sender"], m["text"]
                refs = expected["mentions"]
                if key in self.plans and self.plans[key] != refs:
                    raise ValueError("conflicting reference plan")
                self.plans[key] = refs

    async def pseudonymize(self, conversation, *, roster, registry):
        mentions = []
        for m in conversation["latest_messages"]:
            mentions += [IdentityMention(message_id=m["id"],**r)
                         for r in self.plans[(m["sender"],m["text"])]]
        app = apply_identity_plan(
            conversation, IdentityPlan(mentions=mentions), roster=roster, registry=registry)
        partial = bool(app.refusals) or bool(app.unresolved_positions) or bool(app.counts.get("ambiguous"))
        return IdentityRun("ready",conversation=app.conversation,registry_state=app.registry_state,
                           counts=app.counts,coverage_candidates=app.unresolved_positions,calls=0,
                           partial=partial,refusals=dict(app.refusals))


def verify_rows(store, expected):
    for row in store.db.execute("SELECT message_id,sender,text,child FROM messages"):
        want = expected[row["message_id"]]
        if row["sender"] != want["sender"] or row["text"] != want["text"]:
            raise AssertionError(f"{row['message_id']}: actual={dict(row)} expected={want}")
        assert bool(row["child"]) == want["sender"].endswith(" (monitored child)")


async def replay(fixture, path, detector):
    summary = Counter()
    underlying = detector
    class CountingDetector:
        calls = 0
        async def pseudonymize(self, *args, **kwargs):
            result = await underlying.pseudonymize(*args, **kwargs)
            self.calls += result.calls
            return result
    detector = CountingDetector()
    def open_store():
        return ReplayStore(path)
    for i,batch in enumerate(fixture["batches"]):
        # Reopen the SQLite state on EVERY batch to test actual restart persistence.
        store = open_store()
        try:
            snapshot = store.snapshot()
            if batch.get("inject_rollback"):
                try:
                    await store.ingest(batch,fixture["sessions"],detector,fail_before_commit=True)
                except HeldBatch as e:
                    if str(e) != "injected transaction failure":
                        raise
                else:
                    raise AssertionError("expected injected rollback")
                assert store.snapshot() == snapshot
                summary["rollback_checks"] += 1
            result = await store.ingest(batch,fixture["sessions"],detector)
            verify_rows(store,fixture["expected"])
            summary["inserted"] += result["inserted"]
            summary["calls"] += result["calls"]
            summary["context_windows"] += sum(w["context_count"]>0 for w in result["windows"])
            # Same batch retry, then same messages in a differently named batch.
            committed = store.snapshot()
            for retry in (batch,dict(batch,batch_id=batch["batch_id"]+"-resend")):
                dup = await store.ingest(retry,fixture["sessions"],detector)
                assert dup["inserted"] == dup["calls"] == 0
                assert dup["duplicates"] == len(batch["messages"])
                assert store.snapshot() == committed
                summary["retry_checks"] += 1
            print(f'{i+1}/{len(fixture["batches"])} {batch["batch_id"]} PASS '
                  f'{result["inserted"]} new, {result["calls"]} calls',flush=True)
        finally:
            store.close()
    store = open_store()
    try:
        # Exact message revision conflict must not silently overwrite a transformed row.
        conflict = deepcopy(fixture["batches"][0])
        m = conflict["messages"][0]
        envelope = json.loads(m["data"])
        envelope["Message"] = {"conversation":"revision probe"}
        m["data"] = json.dumps(envelope,ensure_ascii=False)
        m["sha256"] = hashlib.sha256(m["data"].encode()).hexdigest()
        conflict["messages"] = [m]
        before=store.snapshot()
        try:
            await store.ingest(conflict,fixture["sessions"],detector)
        except HeldBatch as e:
            assert "revision conflict" in str(e)
        else:
            raise AssertionError("revision was not held")
        assert store.snapshot() == before
        summary["revision_checks"] += 1
        verify_rows(store,fixture["expected"])
        assert summary["inserted"] == len(fixture["expected"])
        # Verify the analyzer-facing labels and explicit child flags on every day.
        for row in store.db.execute("SELECT DISTINCT scope,epoch FROM messages"):
            child_key,_ = json.loads(row["scope"])
            name=next(v["child_name"] for v in fixture["sessions"].values()
                      if v["child_key"]==child_key)
            day=datetime.fromtimestamp(row["epoch"],ZONE).date()
            payload=store.analyzer_payload(row["scope"],name,day)
            for message in payload["messages"]:
                want=fixture["expected"][message["id"]]
                assert message["text"]==want["text"]
                child=want["sender"].endswith(" (monitored child)")
                assert message.get("is_monitored_child",False)==child
                assert message["sender"]==(name if child else want["sender"])
        summary["scopes"]=store.db.execute("SELECT count(*) FROM state").fetchone()[0]
        summary["batches"]=len(fixture["batches"])
        summary["calls_including_rollback"]=detector.calls
    finally:
        store.close()
    return dict(summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=DEFAULT)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    fixture=json.loads(args.dataset.read_text())
    if fixture["version"]!="waha-identity-replay-v1":
        parser.error("unsupported replay fixture")
    if args.live and fixture.get("scrubbed_fixture") is not True:
        parser.error("live requires explicitly scrubbed fixture")
    async def run():
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"replay.sqlite"
            if args.live:
                import httpx
                from guardmyteen_ai.providers.openai import OpenAIProvider
                model,key=os.getenv("PSEUDONYMIZATION_MODEL"),os.getenv("OPENAI_API_KEY")
                if not model or not key:
                    parser.error("set PSEUDONYMIZATION_MODEL and OPENAI_API_KEY")
                async with httpx.AsyncClient(timeout=90) as client:
                    result=await replay(fixture,path,IdentityPseudonymizer(
                        OpenAIProvider(client,api_key=key,model=model),model=model))
            else:
                result=await replay(fixture,path,ReferenceDetector(fixture))
            print(json.dumps(result,indent=2))
    asyncio.run(run())


if __name__=="__main__":
    main()
