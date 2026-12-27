import json
import unittest

import httpx

from experiments import probe_cognitive_shared_cache as probe
from guardmyteen_ai.providers.openai import OpenAIProvider


class ProbeTests(unittest.TestCase):
    def test_shared_data_and_exact_contracts(self):
        for size in probe.SIZES:
            for _, tasks in probe.bundles(size, "test"):
                self.assertEqual(len({task.data for task in tasks}), 1)
                self.assertEqual(len({task.schema_name for task in tasks}), len(tasks))
                shared = [probe.payload(t, "model", "shared_parallel", "key") for t in tasks]
                self.assertTrue(all(p["input"][:2] == shared[0]["input"][:2] for p in shared))
                for task, candidate in zip(tasks, shared):
                    base = probe.payload(task, "model", "baseline", "unused")
                    self.assertEqual(candidate["input"][2]["text"], base["text"])
                    self.assertEqual(candidate["input"][3]["content"], base["instructions"])
                    self.assertFalse(candidate["store"])
                    self.assertNotIn("previous_response_id", candidate)
                    no_write = probe.payload(task, "model", "no_write", "unused")
                    self.assertEqual(no_write.pop("prompt_cache_options"), {"mode": "explicit"})
                    self.assertEqual(no_write, base)
        self.assertNotEqual(probe.bundles("short", "a")[0][1][0].data,
                            probe.bundles("short", "b")[0][1][0].data)

    def test_cost_missing_is_not_zero(self):
        self.assertAlmostEqual(probe.estimate(1000,20,200,300), 99.5/1_000_000)
        self.assertIsNone(probe.estimate(1000,20,0,None))
        self.assertIsNone(probe.estimate(1000,20,900,200))
        self.assertEqual(probe.estimate(0,0,0,0), 0)

    def test_summary(self):
        rows = []
        for arm, cost in (("baseline", 0.01), ("shared_warm", 0.005)):
            rows.append(dict(size="short", rep=0, bundle="risk", arm=arm, wall_ms=5,
                calls=[dict(stage="severity", status="ok", estimated_usd=cost,
                    input_tokens=100, output_tokens=10, cached_tokens=0,
                    cache_write_tokens=0, labels={"harm_severity":"high"})]))
        summary = probe.summarize(rows)
        self.assertEqual(summary["shared_warm/risk"]["saving_vs_baseline_pct"], 50)
        self.assertEqual(summary["shared_warm/risk"]["matching_baseline_labels"], 1)
        rows[1]["calls"][0]["estimated_usd"] = None
        self.assertIsNone(probe.summarize(rows)["shared_warm/risk"]["saving_vs_baseline_pct"])


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_baseline_and_telemetry(self):
        task = probe.bundles("short", "test")[1][1][0]
        bodies = []
        decision = {"harm_id":"H1", "harm_severity":"high",
                    "reason":"Synthetic insult", "evidence_message_ids":["M1"]}
        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={
                "model":"model", "status":"completed",
                "output":[{"type":"message", "content":[{"type":"output_text",
                          "text":json.dumps(decision)}]}],
                "usage":{"input_tokens":1000,"output_tokens":20,
                         "input_tokens_details":{"cached_tokens":200,"cache_write_tokens":300}},
            })
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAIProvider(client, api_key="dummy", model="model")
            await provider.complete_structured(prompt=task.prompt, data=task.data,
                decision_type=task.contract, schema_name=task.schema_name)
            result = await probe.invoke(client, task, "model", "baseline", "key", probe.RATES)
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["cached_tokens"], 200)
        self.assertEqual(result["cache_write_tokens"], 300)
        self.assertNotIn("reason", result["labels"])

    async def test_http_error_no_body_leak(self):
        task = probe.bundles("short", "test")[1][1][0]
        transport = httpx.MockTransport(lambda request: httpx.Response(400, json={
            "error":{"message":"do not log this", "code":"invalid_value"}}))
        async with httpx.AsyncClient(transport=transport) as client:
            result = await probe.invoke(client, task, "model", "shared_warm", "key", probe.RATES)
        self.assertEqual(result["status"], "error")
        self.assertIn("HTTP 400", result["error"])
        self.assertNotIn("do not log this", str(result))
        self.assertIsNone(result["estimated_usd"])


if __name__ == "__main__":
    unittest.main()
