import json
import unittest
from unittest.mock import AsyncMock

from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import Completion, ProviderError
from experiments.replay_echo import PROMPT
from experiments.replay_parent_message import MESSAGE_INSTRUCTION, PROMPTS, ParentMessageDecision, PrioritizedDecision, decision_schema, priority_route, evaluate, summarize, AttentionDecision, ATTENTION_QUESTION, attention_route, attention_summary, SupportDecision, SUPPORT_QUESTION


class ParentMessageTest(unittest.IsolatedAsyncioTestCase):
    def test_schema_only(self):
        schema = ParentMessageDecision.model_json_schema()
        self.assertEqual(schema["properties"].pop("parent_message")["anyOf"],
                         [{"type": "string"}, {"type": "null"}])
        schema["required"].remove("parent_message")
        self.assertEqual(schema, Decision.model_json_schema())

    async def test_decisions_drafts_and_errors_are_separate(self):
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        row = {"channel": "private", "reason": "U finding", "snapshot": snapshot,
               "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(ParentMessageDecision(parent_should_know=True, reason="Concern",
                evidence_message_ids=["M1"], parent_message="Check in"), "m"),
            Completion(ParentMessageDecision(parent_should_know=False, reason="Benign",
                evidence_message_ids=[], parent_message=None), "m"),
            Completion(ParentMessageDecision(parent_should_know=True, reason="Concern",
                evidence_message_ids=["M1"], parent_message=None), "m"),
            ProviderError("test"),
        ]
        rows = await evaluate([(1, False, row), (2, True, row), (3, False, row), (4, True, row)],
                              provider, "m")
        for call in provider.complete_structured.await_args_list:
            self.assertEqual(call.kwargs["prompt"], PROMPT)
            self.assertEqual(call.kwargs["data"], snapshot)
            self.assertEqual(call.kwargs["schema_name"], "analysis_decision")
        s = summarize(rows)
        self.assertEqual(s["U+message"], dict(TP=2,FN=0,FP=0,TN=1,Errors=1))
        self.assertEqual(s["binary_flips"], 1)
        self.assertEqual(s["inconsistent_drafts"], 1)
        self.assertTrue(rows[0]["evidence_valid"])


    async def test_instructed_changes_only_prompt_suffix(self):
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        row = {"channel": "private", "reason": "U finding", "snapshot": snapshot,
               "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            ParentMessageDecision(parent_should_know=True, reason="Concern",
                                  evidence_message_ids=["M1"], parent_message="Check in"), "m")
        for arm in ("schema-only", "instructed"):
            await evaluate([(1, False, row)], provider, "m", arm)
        original, instructed = [c.kwargs for c in provider.complete_structured.await_args_list]
        self.assertEqual(original.pop("prompt"), PROMPT)
        self.assertEqual(instructed.pop("prompt"), PROMPT + MESSAGE_INSTRUCTION + "\n")
        self.assertEqual(original, instructed)


    async def test_priority_is_single_schema_field_and_does_not_change_decision(self):
        base = ParentMessageDecision.model_json_schema()
        schema = PrioritizedDecision.model_json_schema()
        self.assertEqual(schema["properties"].pop("notify_now")["type"], "boolean")
        schema["required"].remove("notify_now")
        self.assertEqual(base, schema)
        self.assertEqual(PROMPTS["prioritized"], PROMPTS["instructed"])
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        row = {"channel": "group", "reason": "U", "snapshot": snapshot, "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            PrioritizedDecision(parent_should_know=True, reason="Concern",
                                evidence_message_ids=["M1"], parent_message="Draft", notify_now=False), "m")
        rows = await evaluate([(1, False, row)], provider, "m", "prioritized")
        self.assertEqual(provider.complete_structured.call_args.kwargs["decision_type"], decision_schema("prioritized"))
        self.assertEqual(rows[0]["proposed_timing"], "later")
        self.assertEqual(summarize(rows)["U+message"]["TP"], 1)
        self.assertEqual(priority_route({"parent_should_know": False, "notify_now": True}), "inconsistent")
        self.assertEqual(priority_route({"parent_should_know": False, "notify_now": False}), "no_update")
        self.assertEqual(priority_route({"parent_should_know": True, "notify_now": True}), "immediate")


    async def test_attention_is_not_timing(self):
        schema = AttentionDecision.model_json_schema()
        self.assertEqual(schema["properties"].pop("requires_parent_attention")["type"], "boolean")
        schema["required"].remove("requires_parent_attention")
        self.assertEqual(schema, ParentMessageDecision.model_json_schema())
        self.assertIn(ATTENTION_QUESTION, PROMPTS["attention"])
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        source = {"channel": "group", "reason": "U", "snapshot": snapshot, "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            AttentionDecision(parent_should_know=True, reason="Information",
                              evidence_message_ids=["M1"], parent_message="Draft",
                              requires_parent_attention=False), "m")
        rows = await evaluate([(1, True, source)], provider, "m", "attention")
        self.assertEqual(provider.complete_structured.call_args.kwargs["decision_type"], AttentionDecision)
        self.assertEqual(provider.complete_structured.call_args.kwargs["prompt"], PROMPTS["attention"])
        self.assertEqual(attention_route(rows[0]["actual"]), "awareness_only")
        self.assertEqual(attention_summary(rows)["False"]["awareness_only"], 1)
        self.assertEqual(attention_route({"parent_should_know": False,
                                          "requires_parent_attention": True}), "inconsistent")
        self.assertNotIn("proposed_timing", rows[0])


    def test_nonurgent_attention_changes_only_prompt(self):
        self.assertEqual(PROMPTS["attention-nonurgent"], PROMPTS["attention"] +
                         "A situation may require the parent's attention even if it is not urgent.\n")
        self.assertIs(decision_schema("attention-nonurgent"), decision_schema("attention"))


    async def test_support_arm(self):
        self.assertIn(SUPPORT_QUESTION, PROMPTS["support"])
        self.assertNotIn("attention", PROMPTS["support"])
        self.assertNotIn("urgent", PROMPTS["support"])
        self.assertIs(decision_schema("support"), SupportDecision)
        schema = SupportDecision.model_json_schema()
        self.assertEqual(schema["properties"].pop("needs_parent_support")["type"], "boolean")
        schema["required"].remove("needs_parent_support")
        self.assertEqual(schema, ParentMessageDecision.model_json_schema())
        source = {"channel": "private", "reason": "U", "snapshot": json.dumps({"messages": [{"id": "M1"}]}), "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            SupportDecision(parent_should_know=True, reason="Concern",
                            evidence_message_ids=["M1"], parent_message="Draft",
                            needs_parent_support=True), "m")
        rows = await evaluate([(1, False, source)], provider, "m", "support")
        self.assertEqual(provider.complete_structured.call_args.kwargs["decision_type"], SupportDecision)
        self.assertEqual(attention_route(rows[0]["actual"]), "support")
        self.assertEqual(attention_summary(rows)["True"]["support"], 1)
        self.assertEqual(attention_route({"parent_should_know": False, "needs_parent_support": True}), "inconsistent")
        self.assertNotIn("proposed_timing", rows[0])


    async def test_notification_type_is_schema_only(self):
        from experiments.replay_parent_message import (
            NotificationTypeDecision, notification_route, notification_summary)
        self.assertEqual(PROMPTS["notification-type"], PROMPTS["instructed"])
        self.assertIs(decision_schema("notification-type"), NotificationTypeDecision)
        schema = NotificationTypeDecision.model_json_schema()
        field = schema["properties"].pop("notification_type")
        self.assertEqual(field["anyOf"], [
            {"enum": ["security", "exposure"], "type": "string"}, {"type": "null"}])
        self.assertIn("not its severity or urgency", field["description"])
        schema["required"].remove("notification_type")
        self.assertEqual(schema, ParentMessageDecision.model_json_schema())
        source = {"channel": "group", "reason": "U",
                  "snapshot": json.dumps({"messages": [{"id": "M1"}]}), "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            NotificationTypeDecision(parent_should_know=True, notification_type="exposure",
                reason="Concern", evidence_message_ids=["M1"], parent_message="Draft"), "m")
        rows = await evaluate([(1, True, source)], provider, "m", "notification-type")
        self.assertEqual(provider.complete_structured.call_args.kwargs["prompt"], PROMPTS["instructed"])
        self.assertEqual(notification_route(rows[0]["actual"]), "exposure")
        self.assertEqual(notification_summary(rows)["False"]["exposure"], 1)
        self.assertEqual(summarize(rows)["U+message"]["FP"], 1)
        self.assertEqual(notification_route({"parent_should_know": True, "notification_type": None}), "inconsistent")
        self.assertEqual(notification_route({"parent_should_know": False, "notification_type": "security"}), "inconsistent")
        self.assertEqual(notification_route({"parent_should_know": False, "notification_type": None}), "no_update")


    async def test_intent_changes_only_role_prefix(self):
        from experiments.replay_parent_message import TEEN_INTENT, NotificationTypeDecision
        self.assertEqual(PROMPTS["intent"], TEEN_INTENT + PROMPTS["notification-type"])
        self.assertIs(decision_schema("intent"), decision_schema("notification-type"))
        source = {"channel": "group", "reason": "U",
                  "snapshot": json.dumps({"messages": [{"id": "M1"}]}), "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            NotificationTypeDecision(parent_should_know=False, notification_type=None,
                reason="Ordinary life", evidence_message_ids=[], parent_message=None), "m")
        await evaluate([(1, True, source)], provider, "m", "intent")
        call = provider.complete_structured.call_args.kwargs
        self.assertEqual(call["prompt"], PROMPTS["intent"])
        self.assertEqual(call["data"], source["snapshot"])
        self.assertIs(call["decision_type"], NotificationTypeDecision)


    def test_identity_arms_append_only_one_sentence_and_keep_schema(self):
        base = "intent-general-he"
        for arm, suffix in (
            ("intent-general-he-u1", "In group conversations, distinguish carefully between what happens to the monitored child and what happens to other participants.\n"),
            ("intent-general-he-u2", "Do not attribute another participant's statements or experiences to the monitored child.\n"),
        ):
            self.assertEqual(PROMPTS[arm], PROMPTS[base] + suffix)
            self.assertIs(decision_schema(arm), decision_schema(base))

    def test_intent_general_removes_only_examples(self):
        self.assertEqual(PROMPTS["intent-general"], PROMPTS["intent"].replace(
            " such as bullying, social exclusion, blackmail, coercion, and exploitation,", ""))
        self.assertIs(decision_schema("intent-general"), decision_schema("intent"))


    def test_intent_wellbeing_changes_only_emotional_wellbeing_phrase(self):
        self.assertEqual(PROMPTS["intent-wellbeing"], PROMPTS["intent-general"].replace(
            "from harm, while", "from harm and support their emotional wellbeing, while"))
        self.assertIs(decision_schema("intent-wellbeing"), decision_schema("intent-general"))


    def test_intent_social_changes_only_wellbeing_word(self):
        self.assertEqual(PROMPTS["intent-social"], PROMPTS["intent-wellbeing"].replace(
            "emotional wellbeing", "social wellbeing"))
        self.assertIs(decision_schema("intent-social"), decision_schema("intent-wellbeing"))


    def test_intent_general_he_changes_only_parent_message_language(self):
        self.assertEqual(PROMPTS["intent-general-he"], PROMPTS["intent-general"] +
                         "Write parent_message in Hebrew.\n")
        self.assertIs(decision_schema("intent-general-he"), decision_schema("intent-general"))


if __name__ == "__main__":
    unittest.main()
