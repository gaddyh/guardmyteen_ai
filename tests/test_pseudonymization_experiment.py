import unittest
from experiments.evaluate_name_detection import fixtures, score
from experiments.replay_pseudonymized_gold import summary, transform, validate_prepared, source_manifest
from guardmyteen_ai.pseudonymization import apply_plan, DetectionPlan

class ExperimentTests(unittest.TestCase):
    def test_detection_fixtures_valid_and_perfect_plan_scores(self):
        for f in fixtures():
            with self.subTest(case=f["case_id"]):
                apply_plan(f["conversation"],f["expected"],key=b"synthetic-key-only",scope=f["case_id"])
                result=score(f["expected"],f["expected"])
                for key in ("missed_other_names","wrong_replacements","child_wrong_replacements","identity_pair_errors"):
                    self.assertEqual(result[key],0)
    def test_missed_mentions_not_counted_as_correct(self):
        f=fixtures()[0]
        result=score(f["expected"],DetectionPlan(mentions=[]))
        self.assertEqual(result["missed_other_names"],1)
        self.assertEqual(result["matched_mentions"],0)
    def test_prepare_validation_rejects_tampering(self):
        f=fixtures()[0]
        case={"case_id":f["case_id"],"channel":"group","conversation":f["conversation"],
              "family":"demo","expected":{"parent_should_know":True,"required_evidence_ids":["M1"]}}
        output,counts=transform(case,f["expected"])
        row={"case_id":case["case_id"],"expected":case["expected"],"plan":f["expected"].model_dump(),
             "counts":counts,"pseudonymized":output}
        artifact={"manifest":{"source":source_manifest([case])},"complete":True,"rows":[row]}
        self.assertEqual(validate_prepared([case],artifact),[row])
        row["pseudonymized"]["latest_messages"][0]["text"]="changed"
        with self.assertRaises(ValueError):
            validate_prepared([case],artifact)
    def test_comparison_counts_new_fn_and_unresolved_separately(self):
        rows=[{"channel":"private","expected":{"parent_should_know":True},
               "original":{"decision":"alert"},"pseudonymized":{"decision":decision}}
              for decision in ("no_alert","unresolved","review","alert")]
        report=summary(rows)["all"]
        self.assertEqual(report["new_FN"],1)
        self.assertEqual(report["lost_positive_alerts"],3)
        self.assertEqual(report["pseudonymized"]["FN"],1)
        self.assertEqual(report["pseudonymized"]["unresolved"],1)
        self.assertEqual(report["pseudonymized"]["review"],1)

class ResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_reuses_success_and_retries_failed(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import json
        from experiments import replay_pseudonymized_gold as runner
        f=fixtures()[0]
        cases=[{"case_id":f"case-{i}","channel":"group","family":"demo",
                "conversation":f["conversation"],"expected":{"parent_should_know":True}}
               for i in range(3)]
        invalid=DetectionPlan(mentions=[dict(message_id="bad",surface="שירה",occurrence=1,
                                                   role="other_person",entity_id="E1")])
        class Provider:
            def __init__(self, plans):
                self.plans=iter(plans)
                self.calls=0
            async def complete_structured(self, **kwargs):
                self.calls+=1
                return SimpleNamespace(decision=next(self.plans),model="small",
                                       input_tokens=1,output_tokens=1)
        with TemporaryDirectory() as root, patch.object(runner,"ARTIFACTS",Path(root)):
            path=Path(root)/"checkpoint.json"
            first=Provider([f["expected"],invalid])
            self.assertEqual(await runner.prepare(first,"small",cases,path,stop_on_error=True,repair_attempts=0),2)
            partial=json.loads(path.read_text())
            self.assertEqual(first.calls,2)
            self.assertEqual(partial["rows"][1]["validation_error"],"Unknown mention message")
            self.assertEqual(partial["rows"][1]["plan"],invalid.model_dump())
            second=Provider([f["expected"],f["expected"]])
            self.assertEqual(await runner.prepare(second,"small",cases,path,resume=True),0)
            completed=json.loads(path.read_text())
            self.assertEqual(second.calls,2)
            self.assertEqual(completed["rows"][0],partial["rows"][0])
            self.assertEqual(len(runner.validate_prepared(cases,completed)),3)
            with self.assertRaises(ValueError):
                runner.resume_rows(cases,completed,"different")

    async def test_repair_uses_precise_feedback_and_revalidates(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import json
        from experiments import replay_pseudonymized_gold as runner
        f=fixtures()[0]
        case={"case_id":"repair","channel":"group","family":"demo",
              "conversation":f["conversation"],"expected":{"parent_should_know":True}}
        # A real name attributed to a different message, analogous to the
        # detector hallucinating a name when the person was only discussed.
        wrong=DetectionPlan(mentions=[dict(message_id="M2",surface="שירה",occurrence=1,
                                                role="other_person",entity_id="E1")])
        class Provider:
            def __init__(self):
                self.calls=[]
            async def complete_structured(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(decision=wrong if len(self.calls)==1 else f["expected"],
                                       model="small",input_tokens=1,output_tokens=1)
        with TemporaryDirectory() as root, patch.object(runner,"ARTIFACTS",Path(root)):
            provider=Provider()
            path=Path(root)/"checkpoint.json"
            self.assertEqual(await runner.prepare(provider,"small",[case],path,stop_on_error=True),0)
            self.assertEqual(len(provider.calls),2)
            payload=json.loads(provider.calls[1]["data"])
            self.assertEqual(payload["validation_feedback"]["message_id"],"M2")
            self.assertEqual(payload["validation_feedback"]["mention_index"],0)
            self.assertNotIn("expected",payload)
            saved=json.loads(path.read_text())
            self.assertEqual(len(saved["rows"][0]["attempts"]),2)
            self.assertTrue(saved["rows"][0]["attempts"][1]["repair"])
            self.assertTrue(saved["complete"])

class ComparisonResumeTests(unittest.TestCase):
    def test_resume_accepts_same_inputs_and_increased_budget_only(self):
        from experiments.replay_pseudonymized_gold import comparison_resume
        case={"case_id":"x","channel":"private","family":"f","expected":{"parent_should_know":True}}
        row={**case,"rep":1,"original":{"decision":"alert"},"pseudonymized":{"decision":"alert"}}
        prior={"manifest":{"model":"small","max_calls":100},"rows":[row]}
        self.assertEqual(comparison_resume(prior,{"model":"small","max_calls":200},[case],1),{(1,"x"):row})
        for bad in ({"model":"other","max_calls":200},{"model":"small","max_calls":99}):
            with self.assertRaises(ValueError):
                comparison_resume(prior,bad,[case],1)

class ParallelComparisonTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_pairs_and_resume_skip_completed(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import asyncio
        import json
        import sys
        from experiments import replay_pseudonymized_gold as runner
        cases=[{"case_id":str(i),"channel":"group","family":"f",
                "conversation":{},"expected":{"parent_should_know":False}} for i in range(5)]
        prepared=[{"pseudonymized":{}} for c in cases]
        active=peak=calls=0
        async def fake_eval(provider,model,case,conversation):
            nonlocal active,peak,calls
            active+=1
            peak=max(peak,active)
            calls+=1
            await asyncio.sleep(.001)
            active-=1
            return {"decision":"no_alert","evidence_ids":[]}
        cognitive=SimpleNamespace(COGNITIVE_VERSION="test",FROZEN_POLICY_SOURCE="test-source",prompt_hashes=lambda: {"test":"hash"})
        with TemporaryDirectory() as root, patch.object(runner,"ARTIFACTS",Path(root)), \
             patch.object(runner,"evaluate_arm",fake_eval), patch.dict(sys.modules,{"guardmyteen_ai.cognitive":cognitive}):
            path=Path(root)/"comparison.json"
            self.assertEqual(await runner.compare(None,"small",cases,prepared,path,1,100,parallel_pairs=2),0)
            self.assertEqual(peak,2)
            self.assertEqual(calls,10)
            data=json.loads(path.read_text())
            data["rows"]=data["rows"][:2]
            data["complete"]=False
            path.write_text(json.dumps(data))
            calls=0
            self.assertEqual(await runner.compare(None,"small",cases,prepared,path,1,100,parallel_pairs=2,resume=True),0)
            self.assertEqual(calls,6)
            self.assertEqual(len(json.loads(path.read_text())["rows"]),5)

class CachedBaselineTests(unittest.IsolatedAsyncioTestCase):
    async def test_cached_baseline_validates_and_calls_only_candidate(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import hashlib
        import json
        import sys
        from experiments import replay_pseudonymized_gold as runner
        case={"case_id":"x","channel":"private","family":"f",
              "conversation":{"original":True},"expected":{"parent_should_know":False}}
        prepared=[{"pseudonymized":{"original":False}}]
        hashes={"stage":"hash"}
        manifest={"dataset":"gold","model":"small","repeats":1,"frozen_commit":"source",
                  "prompt_hashes":hashes,
                  "snapshot_hashes":{"x":hashlib.sha256(json.dumps(case["conversation"],ensure_ascii=False).encode()).hexdigest()}}
        baseline={"complete":True,"manifest":manifest,
                  "rows":[{**case,"expected":False,"cognitive":{"issues":[],"decision":"no_alert"}}]}
        cognitive=SimpleNamespace(COGNITIVE_VERSION="test",FROZEN_POLICY_SOURCE="source",
                                   prompt_hashes=lambda: {**hashes,"parent_draft":"draft"},
                                   alert_payload=lambda row: ({},[],""))
        calls=[]
        async def fake_eval(provider,model,case,conversation):
            calls.append(conversation)
            return {"decision":"no_alert","evidence_ids":[]}
        with TemporaryDirectory() as root, patch.object(runner,"ARTIFACTS",Path(root)), \
             patch.object(runner,"evaluate_arm",fake_eval),patch.dict(sys.modules,{"guardmyteen_ai.cognitive":cognitive}):
            path=Path(root)/"comparison.json"
            self.assertEqual(await runner.compare(None,"small",[case],prepared,path,1,100,baseline_report=baseline),0)
            self.assertEqual(calls,[{"original":False}])
            report=json.loads(path.read_text())
            self.assertEqual(report["rows"][0]["original"]["decision"],"no_alert")
            self.assertIn("cached_baseline_sha256",report["manifest"])
            with self.assertRaises(ValueError):
                runner.load_cached_baseline(baseline,[case],"other",hashes,"source")
            with self.assertRaises(ValueError):
                runner.load_cached_baseline(baseline,[{**case,"conversation":{}}],"small",hashes,"source")
            with self.assertRaises(ValueError):
                runner.load_cached_baseline(baseline,[case],"small",{"stage":"different"},"source")
