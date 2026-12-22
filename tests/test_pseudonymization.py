import copy
import unittest
from types import SimpleNamespace

from guardmyteen_ai.pseudonymization import (
    DetectionPlan, Mention, apply_plan, detect_names, HEBREW_NAMES, LATIN_NAMES,
)

KEY = b"synthetic-regression-key-not-production"

def convo(*texts):
    messages = [{"id": f"M{i}", "sender": "P1" if i % 2 else "מיקה (monitored child)",
                 "date": "2026-12-20", "time": f"12:0{i}", "text": text}
                for i, text in enumerate(texts, 1)]
    return {"context": {"monitored_child_name": "מיקה", "chat_type": "group",
                        "chat_name": "שירה וקבוצה"},
            "previous_messages": messages[:1], "latest_messages": messages[1:]}

def mention(mid, surface, role="other_person", entity="E1", occurrence=1):
    return Mention(message_id=mid, surface=surface, occurrence=occurrence, role=role,
                   entity_id=entity if role == "other_person" else None)

def apply(block, *mentions):
    return apply_plan(block, DetectionPlan(mentions=list(mentions)), key=KEY, scope="case-1")

class PseudonymizationTests(unittest.TestCase):
    def test_pool_unique(self):
        self.assertGreaterEqual(len(set(HEBREW_NAMES + LATIN_NAMES)), 100)
        self.assertEqual(len(set(HEBREW_NAMES + LATIN_NAMES)), len(HEBREW_NAMES + LATIN_NAMES))

    def test_nicknames_prefix_and_original_unchanged(self):
        block = convo("מיקוש, דברי עם שירה", "מיקמק אמרתי לשירה להגיע")
        original = copy.deepcopy(block)
        plan = [mention("M1","מיקוש","monitored_child"), mention("M1","שירה"),
                mention("M2","מיקמק","monitored_child"), mention("M2","שירה")]
        out, counts = apply(block, *plan)
        alias = out["previous_messages"][0]["text"].split()[-1]
        self.assertNotEqual(alias, "שירה")
        self.assertEqual(out["latest_messages"][0]["text"], f"מיקמק אמרתי ל{alias} להגיע")
        self.assertEqual(out["previous_messages"][0]["text"], f"מיקוש, דברי עם {alias}")
        self.assertEqual(counts, {"other_person":2,"monitored_child":2,"ambiguous":0,"entities_replaced":1})
        self.assertEqual(block, original)
        for section in ("previous_messages","latest_messages"):
            for before, after in zip(block[section],out[section]):
                self.assertEqual({k:v for k,v in before.items() if k!="text"},
                                 {k:v for k,v in after.items() if k!="text"})
        self.assertEqual(out["context"], block["context"])
        self.assertEqual(apply(block,*reversed(plan)), (out,counts))

    def test_homonyms_disambiguated_by_detector(self):
        block = convo("יש אור שמש. אור הגיע. אור חזר", "דנה בסדנה")
        out,_ = apply(block, mention("M1","אור", occurrence=2), mention("M1","אור",occurrence=3),
                      mention("M2","דנה",entity="E2"))
        self.assertTrue(out["previous_messages"][0]["text"].startswith("יש אור שמש. "))
        self.assertTrue(out["latest_messages"][0]["text"].endswith(" בסדנה"))
        with self.assertRaises(ValueError):
            apply(block, mention("M2","דנה",occurrence=2))

    def test_occurrence_counts_only_supported_boundaries(self):
        block = convo("יש סדנה מחר. דנה תגיע?", "אמרתי לדנה להגיע")
        out, counts = apply(block, mention("M1","דנה"), mention("M2","דנה"))
        self.assertTrue(out["previous_messages"][0]["text"].startswith("יש סדנה מחר. "))
        alias = out["previous_messages"][0]["text"].split()[3]
        self.assertEqual(out["latest_messages"][0]["text"], f"אמרתי ל{alias} להגיע")
        self.assertEqual(counts["other_person"],2)
        with self.assertRaises(ValueError):
            apply(block, mention("M1","דנה",occurrence=2))

    def test_ambiguous_and_exact_child_protected(self):
        block = convo("מיקה ומיקי הגיעו", "מיקי?")
        out, counts = apply(block, mention("M1","מיקה","monitored_child"),
                            mention("M1","מיקי","ambiguous"),mention("M2","מיקי","ambiguous"))
        self.assertEqual(out,block)
        self.assertEqual(counts["ambiguous"],2)
        with self.assertRaises(ValueError):
            apply(block,mention("M1","מיקה"))
        with self.assertRaises(ValueError):
            apply(block,mention("M1","יקה"))

    def test_same_surface_different_people(self):
        block = convo("דנה א אמרה לדנה ב", "דנה ב")
        out,_ = apply(block,mention("M1","דנה",entity="E1"),
                      mention("M1","דנה",entity="E2",occurrence=2),
                      mention("M2","דנה",entity="E2"))
        first = out["previous_messages"][0]["text"].split()
        second = out["latest_messages"][0]["text"].split()[0]
        self.assertNotEqual(first[0], second)
        self.assertEqual(first[3], "ל"+second)

    def test_mixed_script_aliases_one_entity(self):
        block = convo("Shira, hi!", "שירוש הגיעה")
        out,_ = apply(block, mention("M1","Shira"),mention("M2","שירוש"))
        self.assertEqual(out["previous_messages"][0]["text"].split(",")[0],
                         out["latest_messages"][0]["text"].split()[0])

    def test_invalid_plan_fails(self):
        block = convo("דנה לוי", "סדנה")
        for plans in [(mention("M9","דנה"),), (mention("M1","דנה",occurrence=0),),
                      (mention("M1","דנה"),mention("M1","דנה לוי")),
                      (mention("M2","דנה"),), (mention("M1","דנה",entity="bad"),),
                      (mention("M1","דנה",occurrence=2),)]:
            with self.subTest(plans=plans), self.assertRaises(ValueError):
                apply(block,*plans)

    def test_empty_plan(self):
        block = convo("בלי שמות", "שלום")
        out, counts = apply(block)
        self.assertEqual(out,block)
        self.assertEqual(sum(counts.values()),0)

class DetectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_structured_call_and_no_rewrite(self):
        class Provider:
            calls = []
            async def complete_structured(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(model="small-model",decision=DetectionPlan(mentions=[]))
        provider = Provider()
        block = convo("מיקמק", "שירה")
        completion = await detect_names(provider,block,model="small-model")
        self.assertEqual(len(provider.calls),1)
        self.assertIs(provider.calls[0]["decision_type"],DetectionPlan)
        self.assertEqual(completion.decision.mentions,[])
        with self.assertRaises(ValueError):
            await detect_names(provider,block,model="other-model")

if __name__ == "__main__":
    unittest.main()
