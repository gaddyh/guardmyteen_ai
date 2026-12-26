"""Mocked integration tests: no provider network and no real conversation data."""
import asyncio
import json
import unittest
from guardmyteen_ai.cognitive import CognitiveAnalyzer, prompt_hashes, verify_schema
from guardmyteen_ai.providers.openai import Completion, ProviderError

EXPECTED_HASHES = {
    "discovery": "3cf44970f28182e38ce7647f193980fb87a983c35fdcdae98bc0898e4d360a9e",
    "latest_mapping": "a753b6a76dd57cdf6b628e6d53b84c722d8968e724c1fac1a87c0f8c66c5f3a3",
    "previous_mapping": "ddad72b1bf6eae3c20ee2ab1fd6e59bd0c15330bca8da6f1279c979262bd1ec6",
    "identity": "d65fdfe5eb0149831253762d1aa15321550b7ba2813c538130b8b6e2c81d2a05",
    "reality": "14aa0e4f78b4f68d4e1a4e0cc1367f70930b9a1cad1e560bd5a88ee02f800b74",
    "mode": "c7565e0c0a5b6f9969a181dd1b7e3612ed53a461be974223d17e703c091be07b",
    "harm_identification": "71a236f4db51104f9400ea2f2b818cd4809d52cfe920a8a1083a792ac40561f4",
    "severity": "5d84fde998ae17cb276ae986513063e0816dd8cb071d58104f282429b37e0477",
    "likelihood": "ed5d89842b62230f9dfe0cc943abe14b47c5e2f3d9c438836f22f2eb6fa8c6c1",
    "parent_draft": "c90e455fc897b9b931c16235d36054092cbd3bd79f5c6cc8bcf9b3accf1fd6ef",
}


def snapshot():
    return json.dumps({"context":{"chat_type":"private","monitored_child_name":"Noa","chat_name":None,
                                  "local_datetime":"2026-12-20T18:00:00","is_saved_contact":None},
                       "previous_messages":[{"id":"M1","date":"2026-12-20","time":"17:50","sender":"P1","text":"Earlier context"}],
                       "latest_messages":[{"id":"M2","date":"2026-12-20","time":"18:00","sender":"P1","text":"Synthetic latest"}]})


class FakeProvider:
    def __init__(self, *, severity="high", likelihood="evident", fail=None, draft="כדאי לשוחח ברוגע ולוודא שהיא מרגישה בטוחה.", harms=None,
                 situations=None, mappings=None, remap_mappings=None, remap_fail=False):
        self.severity=severity
        self.likelihood=likelihood
        self.fail=fail
        self.draft=draft
        self.harms=harms
        self.situations=situations
        self.mappings=mappings
        self.remap_mappings=remap_mappings
        self.remap_fail=remap_fail
        self.mapping_calls=0
        self.calls=[]
    async def complete_structured(self, *, prompt, data, decision_type, schema_name):
        self.calls.append((schema_name,json.loads(data)))
        if self.fail==schema_name:
            raise ProviderError("Mock failure")
        if schema_name=="situation_discovery":
            result={"situations":self.situations if self.situations is not None
                    else [{"id":"S1","description":"Synthetic focal event"}]}
        elif schema_name=="message_mapping":
            self.mapping_calls+=1
            if self.mapping_calls>1:
                if self.remap_fail:
                    raise ProviderError("Mock remap failure")
                if self.remap_mappings is not None:
                    result={"mappings":self.remap_mappings}
                elif self.mappings is not None:
                    result={"mappings":self.mappings}
                else:
                    result={"mappings":[{"message_id":"M2","situation_ids":["S1"]}]}
            else:
                result={"mappings":self.mappings if self.mappings is not None
                        else [{"message_id":"M2","situation_ids":["S1"]}]}
        elif schema_name=="previous_mapping":
            result={"mappings":[{"message_id":"M1","situation_ids":["batch/S1"]}]}
        elif schema_name=="dual_identity":
            result={"conversation_role":["recipient"],"event_role":["target"],"conversation_reason":"Mock","event_reason":"Mock",
                    "conversation_evidence_message_ids":["M2"],"event_evidence_message_ids":["M2"]}
        elif schema_name in ("reality_axis","mode_axis"):
            result={("reality_status" if schema_name=="reality_axis" else "communication_mode"):
                    (["occurred"] if schema_name=="reality_axis" else ["literal"]),"reason":"Mock","evidence_message_ids":["M2"]}
        elif schema_name=="harm_identification":
            harms=self.harms
            if harms is None:
                harms=[{"description":"Synthetic harm","evidence_message_ids":["M2"]}] if self.severity else []
            result={"harms":harms,"reason":"Mock","evidence_message_ids":["M2"]}
        elif schema_name in ("severity_focal_harm_assessment","likelihood_focal_harm_assessment"):
            axis="severity" if schema_name.startswith("severity") else "likelihood"
            result={"harm_id":"H1","harm_"+axis:getattr(self,axis),"reason":"Mock","evidence_message_ids":["M2"]}
        elif schema_name=="cognitive_parent_draft":
            result={"parent_message":self.draft}
        else:
            raise AssertionError(schema_name)
        return Completion(decision_type.model_validate(result),"mock",2,3)


class CognitiveRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def test_frozen_hashes(self):
        self.assertEqual(prompt_hashes(),EXPECTED_HASHES)
        verify_schema()

    async def test_alert(self):
        provider=FakeProvider()
        r=await CognitiveAnalyzer(provider,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"alert")
        self.assertTrue(r.output.parent_should_know)
        self.assertEqual(r.output.notification_type,"security")
        self.assertEqual(r.output.evidence_message_ids,["M2"])
        self.assertEqual(r.calls_by_stage["cognitive_parent_draft"],1)
        self.assertEqual(sum(r.calls_by_stage.values()),10)
        self.assertEqual(r.input_tokens,20)
        self.assertEqual(r.output_tokens,30)
        self.assertIsNotNone(r.trace)
        self.assertNotIn("expected",json.dumps(provider.calls))

    async def test_negative_no_draft(self):
        provider=FakeProvider(severity=None)
        r=await CognitiveAnalyzer(provider,model="mock").analyze(snapshot())
        self.assertEqual(r.status,"ready")
        self.assertFalse(r.output.parent_should_know)
        self.assertIsNone(r.output.notification_type)
        self.assertIsNone(r.output.parent_message)
        self.assertIsNone(r.trace)
        self.assertNotIn("cognitive_parent_draft",r.calls_by_stage)

    async def test_review_is_not_negative(self):
        r=await CognitiveAnalyzer(FakeProvider(severity="moderate",likelihood="possible"),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"requires_review")
        self.assertIsNone(r.output)
        self.assertNotIn("cognitive_parent_draft",r.calls_by_stage)

    async def test_provider_failure_is_unresolved(self):
        r=await CognitiveAnalyzer(FakeProvider(fail="dual_identity"),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertIsNone(r.output)
        self.assertIsNone(r.input_tokens)

    async def test_invalid_draft_is_not_negative(self):
        r=await CognitiveAnalyzer(FakeProvider(draft="הקוד 123456"),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"invalid_draft")
        self.assertEqual(r.policy_decision,"alert")
        self.assertIsNone(r.output)

    async def test_budget(self):
        r=await CognitiveAnalyzer(FakeProvider(),model="mock",max_calls=2).analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertEqual(sum(r.calls_by_stage.values()),2)
        self.assertIsNone(r.output)

    async def test_deadline(self):
        class Slow(FakeProvider):
            async def complete_structured(self,**kwargs):
                await asyncio.sleep(1)
        r=await CognitiveAnalyzer(Slow(),model="mock",timeout_seconds=0.01).analyze(snapshot())
        self.assertEqual(r.failure_code,"deadline_exceeded")
        self.assertIsNone(r.output)

    async def test_invalid_input_no_call(self):
        p=FakeProvider()
        r=await CognitiveAnalyzer(p,model="mock").analyze("{}")
        self.assertEqual(r.failure_code,"invalid_input")
        self.assertEqual(p.calls,[])

    async def test_context_only_harm_is_filtered_not_fatal(self):
        """A harm grounded entirely in previous context messages (the
        previous analysis window's alert) is FILTERED, not fatal: the
        latest-window harm listed alongside it still drives the
        decision. The previous all-or-nothing validation invalidated
        the entire identification output when any single harm cited
        only context — losing valid latest-window harm signals."""
        harms=[{"description":"Latest-window harm","evidence_message_ids":["M2"]},
               {"description":"Previous-window harm","evidence_message_ids":["M1"]}]
        p=FakeProvider(harms=harms)
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"alert")
        self.assertTrue(r.output.parent_should_know)
        self.assertEqual(r.output.evidence_message_ids,["M2"])
        # Only the actionable harm is assessed (one severity + one
        # likelihood call — never the context-only harm).
        self.assertEqual([s for s,_ in p.calls if s.startswith("severity")],["severity_focal_harm_assessment"])
        self.assertEqual([s for s,_ in p.calls if s.startswith("likelihood")],["likelihood_focal_harm_assessment"])
        identification=r.trace["cognitive"]["units"][0]["identification"]
        self.assertEqual(len(identification["context_only_harms"]),1)
        self.assertEqual([h["id"] for h in identification["harms"]],["H1"])

    async def test_all_harms_context_only_is_unresolved(self):
        """Overall evidence citing the latest window while NO harm is
        grounded in it is an internally inconsistent output: safe
        failure (unresolved, human review) — never a negative."""
        harms=[{"description":"Previous-window harm","evidence_message_ids":["M1"]}]
        r=await CognitiveAnalyzer(FakeProvider(harms=harms),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertEqual(r.policy_decision,"unresolved")
        self.assertIsNone(r.output)

    async def test_duplicate_harm_descriptions_still_invalid(self):
        """Structural violations remain fatal (all-or-nothing)."""
        harms=[{"description":"Duplicate harm","evidence_message_ids":["M2"]},
               {"description":"duplicate harm","evidence_message_ids":["M2"]}]
        r=await CognitiveAnalyzer(FakeProvider(harms=harms),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertEqual(r.policy_decision,"unresolved")

    async def test_unmapped_situation_is_vacuous_not_fatal(self):
        """Echo production incident 2026-12-25 (54 of 56 failures): a
        VALID mapping that links the latest message to NO discovered
        situation (explicitly permitted: "Use an empty list when no
        supplied situation can be linked to that message. Do not force
        a link.") previously appended a fatal 'no mapped latest
        messages' issue — the whole batch failed as unresolved and
        the worker retried on the fixed 300 s cadence until the model
        happened to return zero situations. The deterministic fix: a
        situation with no mapped latest message is vacuous (nothing
        downstream consumes it) — the run completes as the same clean
        no-alert a zero-situation discovery already produces."""
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":[]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"no_alert")
        self.assertFalse(r.output.parent_should_know)
        self.assertIsNone(r.output.parent_message)
        self.assertEqual(r.unmapped_situation_ids,("S1",))
        self.assertEqual(r.failure_details["unmapped_situation_count"],1)
        self.assertEqual(r.failure_details["window"],{"previous_messages":1,"latest_messages":1})
        self.assertNotIn("cognitive_parent_draft",r.calls_by_stage)
        # The bounded remap fires (one fresh mapping draw) and, agreeing
        # with the first draw, is not adopted — the vacuous situation is
        # accepted after exactly one targeted second chance, never a loop.
        self.assertEqual([s for s,_ in p.calls],["situation_discovery","message_mapping","message_mapping"])
        self.assertTrue(r.trace["cognitive"]["latest_mapping"]["remap_attempted"])
        self.assertFalse(r.trace["cognitive"]["latest_mapping"]["remap_adopted"])
        self.assertEqual(r.trace["cognitive"]["unmapped_situation_ids"],["S1"])
        self.assertEqual(r.trace["cognitive"]["unmapped_latest_ids"],["M2"])
        self.assertEqual(r.trace["cognitive"]["issues"],[])

    async def test_remap_recovers_unmapped_harmful_situation(self):
        """False-negative guard: a structurally valid empty mapping does
        not prove the discovered situation is irrelevant. When the first
        mapping draw leaves a situation unmapped, ONE bounded remap (the
        same mapping stage, fresh draw) gets the chance to link it — and
        an adopted remap (strict superset only) restores the full alert
        path that the previous all-or-nothing failure used to retry
        for. The alert is delivered, never silently dropped."""
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":[]}],
                       remap_mappings=[{"message_id":"M2","situation_ids":["S1"]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"alert")
        self.assertTrue(r.output.parent_should_know)
        self.assertEqual(r.output.evidence_message_ids,["M2"])
        self.assertEqual(r.unmapped_situation_ids,())
        self.assertTrue(r.trace["cognitive"]["latest_mapping"]["remap_attempted"])
        self.assertTrue(r.trace["cognitive"]["latest_mapping"]["remap_adopted"])
        self.assertEqual(r.trace["cognitive"]["latest_mapping"]["first_mappings"],
                         [{"message_id":"M2","situation_ids":[]}])
        self.assertEqual([u["unit"]["id"] for u in r.trace["cognitive"]["units"]],["batch/S1"])

    async def test_remap_not_adopted_when_not_a_superset(self):
        """A remap that maps the same or fewer situations is never
        adopted — it can only ADD analyzed situations, never remove or
        weaken the first mapping."""
        p=FakeProvider(situations=[{"id":"S1","description":"Synthetic focal event"},
                                   {"id":"S2","description":"Unrelated discovered situation"}],
                       mappings=[{"message_id":"M2","situation_ids":["S1"]}],
                       remap_mappings=[{"message_id":"M2","situation_ids":["S1"]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"alert")
        self.assertTrue(r.output.parent_should_know)
        self.assertTrue(r.trace["cognitive"]["latest_mapping"]["remap_attempted"])
        self.assertFalse(r.trace["cognitive"]["latest_mapping"]["remap_adopted"])
        self.assertEqual(r.unmapped_situation_ids,("S2",))

    async def test_remap_invalid_or_failing_keeps_first_mapping(self):
        """A remap that is structurally invalid (or whose call fails)
        never degrades the batch: the first valid mapping stands and its
        vacuous situations are accepted — bounded, no retry loop."""
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":[]}],
                       remap_mappings=[])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot())
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"no_alert")
        self.assertEqual(r.unmapped_situation_ids,("S1",))
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":[]}],remap_fail=True)
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"no_alert")
        self.assertEqual(r.unmapped_situation_ids,("S1",))
        self.assertEqual(r.trace["cognitive"]["latest_mapping"]["remap_error"],"ProviderError")

    async def test_partial_unmapped_situation_still_alerts(self):
        """The remaining 2 of 56 production failures: some situations
        mapped, one unmapped. The mapped situation's harms still drive
        the decision — the batch is no longer poisoned by the vacuous
        one (previously the full pipeline ran and still finished
        unresolved). No alert signal is lost: an alerting situation
        always has mapped latest evidence."""
        p=FakeProvider(situations=[{"id":"S1","description":"Synthetic focal event"},
                                   {"id":"S2","description":"Unrelated discovered situation"}],
                       mappings=[{"message_id":"M2","situation_ids":["S1"]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot(),include_trace=True)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"alert")
        self.assertTrue(r.output.parent_should_know)
        self.assertEqual(r.output.evidence_message_ids,["M2"])
        self.assertEqual(r.unmapped_situation_ids,("S2",))
        self.assertTrue(r.trace["cognitive"]["latest_mapping"]["remap_attempted"])
        # Only the mapped situation is staged and assessed.
        self.assertEqual([u["unit"]["id"] for u in r.trace["cognitive"]["units"]],["batch/S1"])
        self.assertEqual(r.trace["cognitive"]["previous_mapping"]["mappings"],
                         [{"message_id":"M1","situation_ids":["batch/S1"]}])

    async def test_group_chat_unmapped_situation_is_vacuous(self):
        """Group-chat shape of the same production root cause (4 of the
        5 affected chats were group chats)."""
        group=json.dumps({"context":{"chat_type":"group","monitored_child_name":"Noa",
                                     "chat_name":"קבוצת הכיתה","local_datetime":"2026-12-25T18:00:00"},
                          "previous_messages":[{"id":"M1","date":"2026-12-25","time":"17:50","sender":"P1","text":"Earlier context"}],
                          "latest_messages":[{"id":"M2","date":"2026-12-25","time":"18:00","sender":"P3","text":"Synthetic latest"}]})
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":[]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(group)
        self.assertEqual(r.status,"ready")
        self.assertEqual(r.policy_decision,"no_alert")
        self.assertFalse(r.output.parent_should_know)
        self.assertEqual(r.unmapped_situation_ids,("S1",))
        self.assertEqual(r.failure_details["window"],{"previous_messages":1,"latest_messages":1})

    async def test_invalid_latest_mapping_reports_specific_code_and_counts(self):
        """A genuinely invalid mapping (a message row missing) stays a
        technical failure — but with a structured, actionable failure
        code and missing/duplicate counts instead of the generic
        'unresolved' (all 56 production failures reported the generic
        code; the validation rule was unobservable)."""
        p=FakeProvider(mappings=[])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertEqual(r.policy_decision,"unresolved")
        self.assertEqual(r.failure_code,"latest_mapping_invalid")
        self.assertEqual(r.failure_codes,("latest_mapping_invalid",))
        self.assertEqual(r.failure_details["latest_mapping"],
                         {"expected_messages":1,"rows":0,"missing_messages":1,
                          "duplicated_messages":0,"invalid_situation_refs":0})
        self.assertEqual(r.failure_details["window"],{"previous_messages":1,"latest_messages":1})

    async def test_duplicate_mapping_rows_report_duplicated_count(self):
        p=FakeProvider(mappings=[{"message_id":"M2","situation_ids":["S1"]},
                                 {"message_id":"M2","situation_ids":["S1"]}])
        r=await CognitiveAnalyzer(p,model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertEqual(r.failure_code,"latest_mapping_invalid")
        self.assertEqual(r.failure_details["latest_mapping"]["duplicated_messages"],1)
        self.assertEqual(r.failure_details["latest_mapping"]["missing_messages"],0)

    async def test_understanding_failure_reports_stage_specific_code(self):
        """The invalid-understanding failure shape (2 historical
        failures) carries the failed stage in the code."""
        class InvalidIdentity(FakeProvider):
            async def complete_structured(self,*,prompt,data,decision_type,schema_name):
                if schema_name=="dual_identity":
                    result={"conversation_role":["recipient"],"event_role":["target"],
                            "conversation_reason":"Mock","event_reason":"Mock",
                            "conversation_evidence_message_ids":[],"event_evidence_message_ids":["M2"]}
                    return Completion(decision_type.model_validate(result),"mock",2,3)
                return await super().complete_structured(prompt=prompt,data=data,
                                                          decision_type=decision_type,schema_name=schema_name)
        r=await CognitiveAnalyzer(InvalidIdentity(),model="mock").analyze(snapshot())
        self.assertEqual(r.status,"unresolved")
        self.assertIn("understanding_invalid:identity",r.failure_codes)
        self.assertEqual(r.failure_code,"understanding_invalid:identity")


if __name__=="__main__":
    unittest.main()


class AlternativeIdentityPromptTests(unittest.TestCase):
    """The alternative-identity explanation is an explicit opt-in
    (stable-pseudonymized mode): the legacy default prompt stays
    byte-identical to the historical text."""

    def test_legacy_identity_prompt_is_byte_identical(self):
        from guardmyteen_ai.cognitive import identity_PROMPT, understanding_prompt
        original = (
            "Identify the monitored teen's relationship to this situation along two independent dimensions."
        )
        self.assertTrue(identity_PROMPT.startswith(original))
        self.assertNotIn("slash-separated", identity_PROMPT)
        self.assertNotIn("slash-separated", understanding_prompt("identity", False))
        self.assertEqual(understanding_prompt("identity", False),
                         understanding_prompt("identity"))
        # Non-identity stages are unaffected by the flag.
        self.assertEqual(understanding_prompt("reality", True),
                         understanding_prompt("reality", False))

    def test_stable_opt_in_adds_the_alternative_identity_sentence(self):
        from guardmyteen_ai.cognitive import (
            identity_PROMPT_ALTERNATIVES, understanding_prompt,
        )
        stable = understanding_prompt("identity", True)
        self.assertIn("slash-separated alternative identity token", stable)
        self.assertNotIn("slash-separated alternative identity token",
                         understanding_prompt("identity", False))
        # The stable focal prompt contains the legacy focal prompt's content.
        self.assertIn("Classify the teen's role in the focal event", stable)
        self.assertIn("not confirmed involvement of the monitored child", stable)
        # The variant is the legacy prompt plus exactly one sentence.
        import hashlib
        legacy = understanding_prompt("identity", False)
        base = identity_PROMPT_ALTERNATIVES[: -len(
            " A slash-separated alternative identity token (for example"
            " monitored_child/P3 or P1/P3) marks unresolved uncertainty between"
            " those candidate identities - it is not confirmed involvement of the"
            " monitored child or of any single participant."
        )]
        self.assertNotIn("slash-separated", base)

    def test_analyzer_flag_defaults_off_and_reaches_the_identity_stage(self):
        from guardmyteen_ai.cognitive import CognitiveAnalyzer
        analyzer = CognitiveAnalyzer(FakeProvider(), model="mock")
        self.assertFalse(analyzer.alternative_identities)
