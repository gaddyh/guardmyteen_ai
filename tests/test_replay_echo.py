import asyncio
import json
from types import SimpleNamespace

from experiments import replay_echo as replay


def test_resume_and_exact_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "replay.sqlite"
    db = replay.connect(path)
    db.executescript(replay.SCHEMA)
    snapshot = json.dumps({"messages": [{"id": "M1", "text": "hello"}]})
    with db:
        db.executemany("INSERT INTO meta VALUES (?,?)", [
            ("prompt_sha", replay.PROMPT_SHA), ("start", "a"), ("end", "b")])
        db.executemany("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?)", [
            ("1","e1","x","private",0,snapshot,"old","p","v"),
            ("2","e2","y","group",1,snapshot,"old","p","v")])
    db.close()

    class Fake:
        calls = 0
        def __init__(self, *args, **kwargs):
            pass

        async def complete(self, *, prompt, data):
            assert prompt == replay.PROMPT
            assert data == snapshot
            Fake.calls += 1
            return SimpleNamespace(
                decision=SimpleNamespace(parent_should_know=False, reason="benign",
                                         evidence_message_ids=[]),
                model="mock", input_tokens=5, output_tokens=3)

    class FakeClient:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass

    monkeypatch.setattr(replay.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(replay, "OpenAIProvider", Fake)
    monkeypatch.setenv("OPENAI_API_KEY", "mock")
    asyncio.run(replay.run(path, "mock", 2, 1, False))
    assert Fake.calls == 1
    asyncio.run(replay.run(path, "mock", 2, None, False))
    asyncio.run(replay.run(path, "mock", 2, None, False))
    assert Fake.calls == 2
    with replay.connect(path) as db:
        assert db.execute("SELECT count(*) FROM results WHERE decision=0 AND evidence_valid=1").fetchone()[0] == 2


def test_evidence_is_independent_of_decision():
    d = SimpleNamespace(parent_should_know=True, reason="concern", evidence_message_ids=["M9"])
    assert not replay.evidence_check('{"messages":[{"id":"M1"}]}', d)
