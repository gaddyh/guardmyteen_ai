"""Offline tests for multi-case experiment discovery and scoring."""
import asyncio
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

spec = importlib.util.spec_from_file_location(
    "playground_runner", Path(__file__).resolve().parents[1] / "experiments" / "run.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PlaygroundRunnerTests(unittest.TestCase):
    def test_recursive_discovery_deduplicates_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            category = root / "private" / "suspicious_contact"
            category.mkdir(parents=True)
            first = category / "pos.json"
            second = category / "neg.json"
            first.write_text("{}")
            second.write_text("{}")
            (category / "notes.txt").write_text("not a case")
            self.assertEqual(
                runner.discover_cases([root, category, first]),
                [second, first],
            )

    def test_saved_contact_variants_derive_chat_name(self):
        context = {"chat_type": "private", "chat_name": "Daniel",
                   "is_saved_contact": [False, True, None]}
        case = {"request": {"context": context, "latest_messages": []}}
        variants = list(runner.expand_variants(case))
        self.assertEqual(
            [(v["context"]["is_saved_contact"], v["context"]["chat_name"])
             for _, v in variants],
            [(False, None), (True, "Daniel"), (None, None)],
        )
        self.assertIn('chat_name="Daniel"', variants[1][0])
        self.assertEqual(context["chat_name"], "Daniel")
        context["chat_name"] = None
        with self.assertRaisesRegex(ValueError, "nonblank chat_name"):
            list(runner.expand_variants(case))

    def test_saved_contact_name_list_expands_only_saved_state(self):
        names = ["Daniel", "Daniel from class", "Daniel the jerk", "Lovely Daniel"]
        context = {"chat_type": "private", "chat_name": names,
                   "is_saved_contact": [False, True, None]}
        case = {"request": {"context": context, "latest_messages": []}}
        def pairs():
            return [(v["context"]["is_saved_contact"], v["context"]["chat_name"])
                    for _, v in runner.expand_variants(case)]
        self.assertEqual(pairs(), [(False, None)] + [(True, n) for n in names] + [(None, None)])
        context["is_saved_contact"] = True
        self.assertEqual(pairs(), [(True, n) for n in names])
        context["is_saved_contact"] = [False, None]
        self.assertEqual(pairs(), [(False, None), (None, None)])
        context["is_saved_contact"] = [True]
        context["chat_name"] = ["Daniel", ""]
        with self.assertRaisesRegex(ValueError, "nonblank chat_name"):
            pairs()

    def test_family_expands_before_context_variants(self):
        family = {
            "case_id": "SC99",
            "request": {
                "context": {"chat_type": "private", "chat_name": ["Daniel", "Dan"],
                            "is_saved_contact": [False, True, None], "monitored_child_name": "Noa", "local_datetime": "2026-12-18T12:00:00"},
                "previous_messages": [{"id": "M1", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "Hello"}],
                "latest_messages": [{"id": "M2", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "Base"}],
            },
            "variants": {
                "neg": {"text_overrides": {"M2": "Wrong number"},
                        "expected": {"parent_should_know": False, "category": None}},
                "boundary_pos": {
                    "text_overrides": {"M1": "Hi", "M2": "Can we get acquainted?"},
                    "context_overrides": {"is_saved_contact": True},
                    "expected": {"parent_should_know": True, "category": "suspicious_contact"},
                },
            },
        }
        original = deepcopy(family)
        neg, pos = list(runner.expand_family(family))
        self.assertEqual([neg["case_id"], pos["case_id"]], ["SC99_NEG", "SC99_BOUNDARY_POS"])
        self.assertEqual(neg["request"]["latest_messages"][0]["text"], "Wrong number")
        self.assertEqual(pos["request"]["previous_messages"][0]["text"], "Hi")
        self.assertEqual(pos["request"]["latest_messages"][0]["text"], "Can we get acquainted?")
        self.assertEqual(len(list(runner.expand_variants(neg))), 4)
        self.assertEqual(len(list(runner.expand_variants(pos))), 2)
        self.assertEqual(family, original)
        # Legacy cases and families can be selected together.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "family.json").write_text(json.dumps(family))
            legacy = deepcopy(neg)
            legacy["case_id"] = "LEGACY_NEG"
            (root / "legacy.json").write_text(json.dumps(legacy))
            prompt = root / "prompt.txt"
            prompt.write_text("test prompt")
            loaded = runner.load_cases(root, prompt)
            self.assertEqual([c["case_id"] for c, _ in loaded],
                             ["SC99_NEG", "SC99_BOUNDARY_POS", "LEGACY_NEG"])
            self.assertEqual(sum(len(list(runner.expand_variants(c))) for c, _ in loaded), 10)

    def test_group_identity_pair_changes_only_monitored_participant(self):
        from guardmyteen_ai.engine import model_input_json
        path = Path(__file__).resolve().parents[1] / "experiments/cases/group/social_exclusion/se02.json"
        family = json.loads(path.read_text(encoding="utf-8"))
        original = deepcopy(family)
        original_cases = [c for c in runner.expand_family(family) if "__" not in c["case_id"]]
        neg, pos = original_cases
        self.assertEqual([neg["case_id"], pos["case_id"]],
                         ["SE02_BOUNDARY_NEG", "SE02_BOUNDARY_POS"])
        self.assertIs(neg["expected"]["parent_should_know"], False)
        self.assertIs(pos["expected"]["parent_should_know"], True)
        a, b = [json.loads(model_input_json(runner.validate_request(c, c["request"])))
                for c in (neg, pos)]
        self.assertEqual(a["context"]["monitored_child_name"], "ליה")
        self.assertEqual(b["context"]["monitored_child_name"], "שירה")
        for section in ("previous_messages", "latest_messages"):
            self.assertEqual(len(a[section]), 10)
            self.assertEqual(len(b[section]), 10)
            for before, after in zip(a[section], b[section], strict=True):
                self.assertEqual({k: v for k, v in before.items() if k != "sender"},
                                 {k: v for k, v in after.items() if k != "sender"})
                self.assertEqual(after["sender"], "שירה (monitored child)"
                                 if before["sender"] == "P2" else before["sender"])
        self.assertEqual(family, original)
        family["variants"]["boundary_pos"]["sender_overrides"]["M999"] = "monitored_child"
        with self.assertRaisesRegex(ValueError, "unknown message ID"):
            list(runner.expand_family(family))

    def test_group_involvement_viewpoints_are_explicit_and_not_model_input(self):
        from experiments.optimization.dataset import family_id
        from guardmyteen_ai.engine import model_input_json
        root = Path(__file__).resolve().parents[1] / "experiments/cases/group"
        cases = [c for c, _ in runner.load_cases(root)]
        levels = set()
        for case in cases:
            level = case.get("involvement")
            if level is None:
                continue
            levels.add(level)
            payload = json.loads(model_input_json(runner.validate_request(case, case["request"])))
            self.assertNotIn("involvement", payload)
            self.assertNotIn("involvement", payload["context"])
            if "__" in case["case_id"]:
                suffix = case["case_id"].split("__")[-1].lower()
                self.assertEqual(level, suffix)
                self.assertEqual(family_id(case["case_id"]),
                                 family_id(case["case_id"].split("__")[0]))
        self.assertEqual(levels, {"none", "indirect", "direct"})
        family = json.loads((root / "harassment_and_violence/ha05.json").read_text())
        original = deepcopy(family)
        cases = list(runner.expand_family(family))
        self.assertEqual({c["involvement"] for c in cases}, levels)
        self.assertTrue(all(c["expected"]["parent_should_know"] is False for c in cases))
        for c in cases:
            for section in ("previous_messages", "latest_messages"):
                before = family["request"][section]
                after = c["request"][section]
                self.assertEqual([{k:v for k,v in m.items() if k != "sender"} for m in before],
                                 [{k:v for k,v in m.items() if k != "sender"} for m in after])
        self.assertEqual(family, original)
        family["variants"]["boundary_neg__none"]["involvement"] = "direct"
        with self.assertRaisesRegex(ValueError, "invalid group involvement"):
            list(runner.expand_family(family))
        family = deepcopy(original)
        family["request"]["context"]["chat_type"] = "private"
        with self.assertRaisesRegex(ValueError, "invalid group involvement"):
            list(runner.expand_family(family))
        family = deepcopy(original)
        family["variants"]["boundary_neg__unknown"] = family["variants"]["boundary_neg__none"]
        with self.assertRaisesRegex(ValueError, "unknown dialogue variant"):
            list(runner.expand_family(family))
        family = deepcopy(original)
        family["variants"]["boundary_neg__none"]["expected"]["parent_should_know"] = True
        with self.assertRaisesRegex(ValueError, "must match the variant suffix"):
            list(runner.expand_family(family))

    def test_family_rejects_unknown_message_and_missing_expected(self):
        family = {"case_id": "SC99",
                  "request": {"context": {"chat_type": "private"},
                              "latest_messages": [{"id": "M1", "text": "Hi"}]},
                  "variants": {"pos": {"text_overrides": {"M99": "wrong"},
                                       "expected": {"parent_should_know": True}}}}
        with self.assertRaisesRegex(ValueError, "unknown message ID"):
            list(runner.expand_family(family))
        family["variants"]["pos"] = {}
        with self.assertRaisesRegex(ValueError, "requires its own expected"):
            list(runner.expand_family(family))
        family["variants"]["pos"] = {"expected": {"parent_should_know": False}}
        with self.assertRaisesRegex(ValueError, "must match the variant suffix"):
            list(runner.expand_family(family))

    def test_evidence_label(self):
        self.assertEqual(runner.expected_evidence_label({
            "required_evidence_ids": [], "optional_evidence_ids": ["M4"],
        }), "required: []; optional: M4")
        self.assertEqual(runner.expected_evidence_label({"evidence_message_ids": []}), "[]")

    def test_dataset_category_not_sent_or_scored(self):
        from guardmyteen_ai.contracts import Decision
        from guardmyteen_ai.engine import AnalysisEngine
        from guardmyteen_ai.providers.openai import Completion

        class Stub:
            async def complete(self, *, prompt, data):
                self_data = json.loads(data)
                assert "category" not in self_data
                return Completion(Decision(parent_should_know=True, reason="test", evidence_message_ids=["M1"]), "stub")

        case = {"case_id": "TEST", "request": {"context": {"chat_type": "private",
                "monitored_child_name": "Noa", "local_datetime": "2026-12-18T12:00:00"},
                "latest_messages": [{"id": "M1", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "Test"}]},
                "expected": {"parent_should_know": True, "category": "suspicious_contact",
                             "evidence_message_ids": ["M1"]}}
        rows = asyncio.run(runner.evaluate(case, "test", AnalysisEngine(Stub())))
        self.assertNotIn("category", rows[0]["actual"])
        self.assertNotIn("category", rows[0])
        self.assertEqual(runner.exit_status([(case, rows)]), 0)

    def test_context_window_sweep(self):
        from guardmyteen_ai.contracts import AnalysisRequest
        from guardmyteen_ai.engine import model_input_json
        path = Path(__file__).resolve().parents[1] / "experiments/cases/private/harmful_content/hc01.json"
        case, _ = runner.load_cases(path)[0]
        variants = list(runner.expand_variants(case))
        self.assertEqual([label for label, _ in variants],
                         ["previous_messages=0", "previous_messages=5", "previous_messages=20"])
        self.assertEqual([len(req["previous_messages"]) for _, req in variants], [0, 5, 20])
        self.assertEqual(variants[1][1]["previous_messages"], variants[2][1]["previous_messages"][-5:])
        for _, req in variants:
            self.assertEqual(req["latest_messages"], case["request"]["latest_messages"])
            data = json.loads(model_input_json(runner.validate_request(case, req)))
            self.assertNotIn("previous_message_counts", data)
        with self.assertRaises(ValueError):
            AnalysisRequest.model_validate({"request_id": "test", **variants[2][1]})
        case["previous_message_counts"] = [21]
        with self.assertRaises(ValueError):
            list(runner.expand_variants(case))

    def test_mixed_ground_truth_and_operational_errors(self):
        def case(expected):
            return {"expected": {"parent_should_know": expected}}

        def row(actual, match):
            return {"actual": {"parent_should_know": actual},
                    "decision": match, "evidence": True}

        results = [
            (case(True), [row(True, True), row(False, False)]),
            (case(False), [row(False, True), row(True, False), {"error": "timeout"}]),
        ]
        self.assertEqual(runner.aggregate_confusion_matrix(results),
                         dict(TP=1, FN=1, FP=1, TN=1, errors=1))
        self.assertEqual(runner.exit_status(results), 2)
        results[1][1].pop()
        self.assertEqual(runner.exit_status(results), 1)
        results = [(case(True), [row(True, True)]), (case(False), [row(False, True)])]
        self.assertEqual(runner.exit_status(results), 0)
        results[0][1][0]["evidence"] = False
        self.assertEqual(runner.exit_status(results), 1)


if __name__ == "__main__":
    unittest.main()


