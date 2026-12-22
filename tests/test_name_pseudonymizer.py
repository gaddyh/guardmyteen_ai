import unittest
from types import SimpleNamespace

from guardmyteen_ai.name_pseudonymizer import NamePseudonymizer
from guardmyteen_ai.pseudonymization import DetectionPlan


def case(text):
    return {"context":{"chat_type":"private","monitored_child_name":"מיקה"},
            "previous_messages":[],"latest_messages":[{"id":"M1","sender":"P1","text":text}]}

def plan(*mentions):
    return DetectionPlan(mentions=[dict(message_id="M1",surface=s,occurrence=n,
                                        role=role,entity_id="E1" if role=="other_person" else None)
                                        for s,n,role in mentions])

class Provider:
    def __init__(self,*plans):
        self.plans=iter(plans)
        self.calls=0
    async def complete_structured(self,**kwargs):
        self.calls+=1
        return SimpleNamespace(decision=next(self.plans),model="small",input_tokens=10,output_tokens=5)

def runtime(provider,**kwargs):
    return NamePseudonymizer(provider,model="small",key=b"fixture-key-only",**kwargs)

class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_ready_no_raw_plan_by_default(self):
        provider=Provider(plan(("שירה",1,"other_person"),("מיקוש",1,"monitored_child")))
        source=case("שירה אמרה למיקוש להגיע")
        result=await runtime(provider).pseudonymize(source,scope="opaque-block")
        self.assertEqual(result.status,"ready")
        self.assertEqual(result.calls,1)
        self.assertEqual(result.input_tokens,10)
        self.assertIsNone(result.plan)
        self.assertIn("מיקוש",result.conversation["latest_messages"][0]["text"])
        self.assertNotIn("שירה",result.conversation["latest_messages"][0]["text"])
        self.assertIn("שירה",source["latest_messages"][0]["text"])

    async def test_missed_repeat_needs_review(self):
        provider=Provider(plan(("שירה",1,"other_person")))
        result=await runtime(provider).pseudonymize(case("אמרתי לשירה, ושירה ענתה"),scope="block")
        self.assertEqual(result.status,"review_required")
        self.assertEqual(len(result.coverage_candidates),1)

    async def test_homonym_also_flagged_not_silently_replaced(self):
        result=await runtime(Provider(plan(("אור",2,"other_person")))).pseudonymize(
            case("אור השמש. אור בא"),scope="block")
        self.assertEqual(result.status,"review_required")
        self.assertIn("אור השמש",result.conversation["latest_messages"][0]["text"])

    async def test_unresolved_no_original_fallback(self):
        provider=Provider(plan(("שםשאינו",1,"other_person")))
        result=await runtime(provider,repair_attempts=0).pseudonymize(case("שלום"),scope="block")
        self.assertEqual(result.status,"unresolved")
        self.assertIsNone(result.conversation)

    async def test_raw_waha_rejected_before_provider_call(self):
        provider=Provider()
        result=await runtime(provider).pseudonymize({"messages":[{"from":"123@c.us"}]},scope="block")
        self.assertEqual(result.status,"unresolved")
        self.assertEqual(provider.calls,0)

    async def test_ambiguous_preserved_but_review_required(self):
        result=await runtime(Provider(plan(("מיקי",1,"ambiguous")))).pseudonymize(case("מיקי?"),scope="block")
        self.assertEqual(result.status,"review_required")
        self.assertEqual(result.conversation,case("מיקי?"))
