import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from experiments.optimization.dataset import load_items, fingerprint
from experiments.optimization.run_unsure import (TriageDecision, compare_baseline,
                                                evaluate_item, main, summarize, triage_prompt)
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.engine import ANALYZERS
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

CASES = Path(__file__).resolve().parents[1] / "experiments" / "cases"


class UnsureExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_items([CASES], "private")
        cls.pos = next(i for i in cls.items if i.expected["parent_should_know"])
        cls.neg = next(i for i in cls.items if not i.expected["parent_should_know"])

    def test_matrix_deferrals_and_errors_not_negative_or_correct(self):
        few = [self.pos, self.neg]
        out = summarize(few, {self.pos.key: {"decision": "unsure"},
                              self.neg.key: {"decision": "unsure"}})
        self.assertEqual(out["deferred_positive"], 1)
        self.assertEqual(out["deferred_negative"], 1)
        self.assertEqual(out["coverage"], 0)
        self.assertIsNone(out["selective_accuracy"])
        self.assertEqual(out["decision_correct_now"], 0)
        self.assertEqual(out["immediate_positive_recall"], 0)
        out = summarize(few, {self.pos.key: {"decision": "error"},
                              self.neg.key: {"decision": "false", "evidence_ok": True}})
        self.assertEqual(out["errors"], 1)
        self.assertEqual(out["FN"], 0)
        self.assertEqual(out["coverage"], 0.5)
        self.assertEqual(out["selective_accuracy"], 1)
        self.assertEqual(out["evidence_evaluated"], 1)

    def test_prior_comparison_requires_matching_gold_and_model(self):
        few = [self.pos, self.neg]
        report = {"channel": "private", "model": "fake", "gold_sha256": fingerprint(few),
                  "gold": {"rounds": [{"round": 1, "cases": [
                      {"case": self.pos.key, "baseline": {"label": "TP"}},
                      {"case": self.neg.key, "baseline": {"label": "FP"}}]}]}}
        rows = {i.key: {"decision": "unsure"} for i in few}
        result = compare_baseline(few, rows, report, "fake")
        self.assertEqual(result["transitions"]["FP"]["unsure"], 1)
        self.assertEqual(result["transitions"]["TP"]["unsure"], 1)
        with self.assertRaises(ValueError):
            compare_baseline(few, rows, report, "another")
        with self.assertRaises(ValueError):
            compare_baseline(few, rows, {**report, "gold_sha256": "bad"}, "fake")

    def test_same_transport_envelope_and_binary_schema(self):
        current = self.pos
        latest = json.loads(current.conversation)["latest_messages"][0]["id"]
        seen = []
        def handler(request):
            body = json.loads(request.content)
            seen.append(body)
            if body["text"]["format"]["name"] == "analysis_decision":
                data = {"parent_should_know": True, "reason": "test", "evidence_message_ids": [latest]}
            else:
                data = {"decision": "unsure", "reason": "Which activity are they discussing?",
                        "evidence_message_ids": [latest]}
            return httpx.Response(200, json={"status":"completed","model":"fake","usage": {},
                  "output":[{"type":"message","content":[{"type":"output_text","text":json.dumps(data)}]}]})
        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAIProvider(client, api_key="fake", model="fake")
                original = await provider.complete(prompt=ANALYZERS["private"].PROMPT, data=current.conversation)
                self.assertIs(original.decision.parent_should_know, True)
                actual = await evaluate_item(current, provider, triage_prompt())
                self.assertEqual(actual["decision"], "unsure")
                self.assertIsNone(actual["evidence_ok"])
        asyncio.run(run())
        self.assertEqual(seen[0]["input"], seen[1]["input"])
        self.assertEqual(seen[0]["input"], current.conversation)
        self.assertEqual(seen[0]["text"]["format"]["schema"], Decision.model_json_schema())
        self.assertEqual(seen[1]["text"]["format"]["schema"], TriageDecision.model_json_schema())
        self.assertFalse(seen[1]["store"])
        self.assertIn(ANALYZERS["private"].PROMPT, triage_prompt())

    def test_unsure_requires_latest_evidence(self):
        def handler(request):
            return httpx.Response(200, json={"status":"completed","model":"fake",
                  "output":[{"type":"message","content":[{"type":"output_text","text":json.dumps(
                      {"decision":"unsure","reason":"ambiguous","evidence_message_ids":[]})}]}]})
        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(ProviderError):
                    await evaluate_item(self.pos, OpenAIProvider(client, api_key="fake", model="fake"),
                                        triage_prompt())
        asyncio.run(run())

    def test_cli_saved_report_without_network(self):
        async def fake(items, model, key, prompt):
            return {i.key: {"decision": "true" if i.expected["parent_should_know"] else "false",
                            "evidence_ok": True} for i in items}
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENAI_API_KEY":"fake","OPENAI_MODEL":"fake"}), \
             patch("experiments.optimization.run_unsure.assess", side_effect=fake):
            p = Path(tmp)/"result"
            self.assertEqual(main(["--output", str(p)]), 0)
            report = json.loads((p/"report.json").read_text())
            self.assertEqual(report["student_calls"], len(self.items))
            self.assertEqual(report["triage"]["coverage"], 1)
            self.assertEqual(report["triage"]["selective_accuracy"], 1)
            self.assertTrue((p/"prompt.txt").exists())


if __name__ == "__main__":
    unittest.main()
