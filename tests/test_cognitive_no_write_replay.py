import unittest

from experiments.replay_cognitive_no_write import Meter, summarize
from guardmyteen_ai.providers.openai import Completion, ProviderError


class ReplayTests(unittest.TestCase):
    def test_paired_regressions(self):
        def result(decision, hit=True):
            return {"decision": decision, "required_evidence_hit": hit}
        rows = [
            {"expected": True, "baseline": result("alert"), "no_write": result("no_alert")},
            {"expected": False, "baseline": result("no_alert"), "no_write": result("alert")},
            {"expected": True, "baseline": result("alert"), "no_write": result("alert", False)},
            {"expected": True, "baseline": result("review"), "no_write": result("unresolved")},
        ]
        s = summarize(rows)
        self.assertEqual(s["lost_positive_alerts"], 1)
        self.assertEqual(s["new_false_alerts"], 1)
        self.assertEqual(s["new_evidence_misses"], 1)
        self.assertEqual(s["decision_flips"], 3)
        self.assertEqual(s["no_write"]["positive_not_detected"], 2)
        self.assertEqual(s["no_write"]["unresolved"], 1)


class MeterTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_and_zero_distinct_with_budget(self):
        class Provider:
            async def complete_structured(self, **kwargs):
                return Completion(None, "test", 100, 20, None, 0)
        meter = Meter(Provider(), 1)
        await meter.complete_structured()
        with self.assertRaises(ProviderError):
            await meter.complete_structured()
        t = meter.telemetry()
        self.assertEqual(t["calls"], 1)
        self.assertEqual(t["cached_input_tokens"]["known"], 0)
        self.assertEqual(t["cache_write_tokens"], {"known": 1, "total_known": 0})


class ConcurrentReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_global_call_bound_and_completed_pair_checkpoint(self):
        import asyncio
        import httpx
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from experiments.replay_cognitive_no_write import run

        active = peak = 0
        class Provider:
            def __init__(self, *args, **kwargs):
                pass
            async def complete_structured(self, **kwargs):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0.01)
                    return Completion(None, "test", 100, 20, 0, 0)
                finally:
                    active -= 1

        async def evaluator(meter, model, case, conversation):
            await asyncio.gather(*(meter.complete_structured() for _ in range(3)))
            return {"decision": "no_alert", "evidence_ids": []}

        args = SimpleNamespace(case_index=None, repeats=1, max_concurrency=2,
                               parallel_pairs=3, aa_control=False, max_calls=50)
        cases = [{"case_id": str(i), "channel": "private", "conversation": {},
                  "expected": {"parent_should_know": False}} for i in range(4)]
        manifest = {"aa_control": False, "selected_indices": None}
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(500)))
        with TemporaryDirectory() as tmp, patch(
            "experiments.replay_cognitive_no_write.OpenAIProvider", Provider
        ), patch("experiments.replay_cognitive_no_write.httpx.AsyncClient", return_value=client):
            path = Path(tmp) / "checkpoint.json"
            report = await run(args, cases, "test", "dummy", manifest, path, evaluator)
            self.assertEqual(json.loads(path.read_text()), report)
        self.assertEqual(peak, 2)
        self.assertTrue(report["complete"])
        self.assertTrue(report["paired_screen_pass"])
        self.assertEqual([r["index"] for r in report["rows"]], [1, 2, 3, 4])
        self.assertEqual(report["usage"]["baseline"]["calls"], 12)
