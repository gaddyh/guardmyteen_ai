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
