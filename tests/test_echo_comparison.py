import json
import sys
import types
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from experiments.optimization.run_echo_comparison import echo_rows
from experiments.optimization.echo_security_bridge import conversation_from_item
from experiments.optimization.run_abc import evaluate, three_prompts


class EchoComparisonTests(unittest.TestCase):
    def test_bridge_preserves_messages_and_uses_identity_marker(self):
        fake_domain = types.ModuleType("echo_v2.domain.guard_simple")
        fake_domain.SimpleConversation = SimpleNamespace
        fake_domain.SimpleConversationMessage = SimpleNamespace
        data = {
            "context": {"chat_type": "private", "monitored_child_name": "Mika",
                        "local_datetime": "2026-12-18T15:01:00"},
            "previous_messages": [{"id": "M1", "sender": "Mika", "text": "hello",
                                   "date": "2026-12-17", "time": "10:00"}],
            "latest_messages": [{"id": "M2", "sender": "Mika (monitored child)", "text": "hi",
                                 "date": "2026-12-18", "time": "15:00"}],
        }
        with patch.dict(sys.modules, {"echo_v2.domain.guard_simple": fake_domain}):
            c = conversation_from_item(data, "HO00")
        self.assertEqual([m.id for m in c.messages], ["M1", "M2"])
        self.assertEqual([m.text for m in c.messages], ["hello", "hi"])
        self.assertEqual([m.sender for m in c.messages], ["Mika", "Mika"])
        self.assertEqual([m.is_monitored_child for m in c.messages], [False, True])
        self.assertEqual(c.pending_message_ids, ("M2",))
        self.assertLess(c.window_start, c.window_end)

    def test_echo_scores_binary_decision_and_never_sends_gold(self):
        items = [SimpleNamespace(case_id="HO01", key="HO01 / base", family="HO01",
                                 conversation=json.dumps({"context": {}, "latest_messages": []}),
                                 expected={"parent_should_know": False,
                                           "required_evidence_ids": [], "optional_evidence_ids": []})]
        def invoke(request):
            self.assertEqual(request["model"], "fake")
            self.assertNotIn("expected", request["items"][0])
            self.assertEqual(set(request["items"][0]), {"case_id", "key", "conversation"})
            return {items[0].key: {"parent_should_know": True, "reason": "example",
                                   "evidence_message_ids": []}}
        rows = echo_rows(items, "fake", invoke=invoke)
        self.assertEqual(rows[items[0].key]["label"], "FP")
        def null(request):
            return {items[0].key: {"parent_should_know": None}}
        self.assertIn("error", echo_rows(items, "fake", invoke=null)[items[0].key])

    def test_order_and_paired_comparison(self):
        item = SimpleNamespace(key="HO01 / base", family="HO01")
        prompts = {"E": "native Echo", "C": three_prompts()["C"]}
        order = []
        def fake(items, prompt, model, key, *, include_details):
            arm = next(a for a,p in prompts.items() if p == prompt)
            order.append(arm)
            return {item.key: {"label": "FP" if arm == "E" else "TN", "evidence_ok": True}}
        result = evaluate([item], prompts, "fake", "fake", 3, assess=fake)
        self.assertEqual(order, list("ECCEEC"))
        self.assertEqual(result["summary"]["C"]["TN"], 3)
        self.assertTrue(result["paired_comparisons"]["E->C"]["fp_improved"])

    def test_gold_mode_skips_heldout_and_uses_56_items(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.optimization.run_echo_comparison import main

        items = [SimpleNamespace(key=f"G{i}", family=f"G{i}", conversation=str(i),
                                 expected={"parent_should_know": i < 29}) for i in range(56)]
        meta = {"prompt": "native Echo", "prompt_version": "test"}
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            interpreter = repo / "python"
            interpreter.touch()
            output = StringIO()
            with patch("experiments.optimization.run_echo_comparison.subprocess.check_output",
                       side_effect=["test-sha\n", ""]), \
                 patch("experiments.optimization.run_echo_comparison.echo_request", return_value=meta), \
                 patch("experiments.optimization.run_echo_comparison.load_items", return_value=items), \
                 patch("experiments.optimization.run_echo_comparison.load_review_items") as heldout, \
                 patch("experiments.optimization.run_echo_comparison.check_heldout") as overlap, \
                 redirect_stdout(output):
                self.assertEqual(main(["--echo-repo", str(repo), "--echo-python", str(interpreter),
                                       "--dataset", "gold", "--dry-run"]), 0)
                heldout.assert_not_called()
                overlap.assert_not_called()
            manifest = json.loads(output.getvalue())
            self.assertEqual(manifest["dataset"], "gold")
            self.assertEqual(manifest["cases"], 56)
            self.assertEqual(manifest["student_calls"], 336)
            self.assertNotIn("heldout_sha256", manifest)
