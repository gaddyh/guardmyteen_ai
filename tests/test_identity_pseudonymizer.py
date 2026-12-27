import asyncio
import json
import unittest
from datetime import date
from types import SimpleNamespace

from guardmyteen_ai.identity_pseudonymizer import (
    ChatIdentityRegistry, IdentityPlan, IdentityPlanError, IdentityPseudonymizer,
    apply_identity_plan, period_scope,
)

KEY=b"fixture-key-not-production"
SCOPE="test-chat-period"
def registry(state=None):
    return ChatIdentityRegistry(key=KEY,scope=SCOPE,state=state)

def block(*messages,child="מיקה"):
    return {"context":{"chat_type":"group","monitored_child_name":child},
            "previous_messages":[],
            "latest_messages":[{"id":f"M{i}","sender":sender,"text":text}
                               for i,(sender,text) in enumerate(messages,1)]}

def context_block(previous,*latest,child="מיקה"):
    """A conversation whose previous_messages are ALREADY-PSEUDONYMIZED,
    committed history (Echo's immutable context window): latest IDs
    continue the numbering, as in the production ingestion shape."""
    def rows(messages,start):
        return [{"id":f"M{i}","sender":sender,"text":text}
                for i,(sender,text) in enumerate(messages,start)]
    return {"context":{"chat_type":"group","monitored_child_name":child},
            "previous_messages":rows(previous,1),
            "latest_messages":rows(latest,len(previous)+1)}

def mention(mid,surface,role,entity=None,occurrence=1,evidence=None,alternatives=None):
    return dict(message_id=mid,surface=surface,occurrence=occurrence,
                role=role,entity_id=entity,evidence_message_id=evidence,
                alternatives=alternatives)

def seeded(next_p):
    """A registry whose allocation sequence starts above the request-local
    sender labels used in these blocks (the unified namespace: senders and
    names share one sequence, so tests seed next_p accordingly)."""
    state=registry().snapshot(); state["next_p"]=next_p
    return registry(state)

def apply(c,*mentions,roster=None,state=None,historical=None):
    """The 4-tuple the tests unpack (conversation, counts, unresolved
    positions, registry state); `apply_full` exposes the complete
    application incl. the per-reason refusal counts."""
    app=apply_identity_plan(c,IdentityPlan(mentions=list(mentions)),roster=roster or {},
                            registry=state or registry(),
                            historical_alias_candidates=historical)
    return app.conversation,app.counts,app.unresolved_positions,app.registry_state

def apply_full(c,*mentions,roster=None,state=None,historical=None):
    return apply_identity_plan(c,IdentityPlan(mentions=list(mentions)),roster=roster or {},
                               registry=state or registry(),
                               historical_alias_candidates=historical)

class RegistryTests(unittest.TestCase):
    def test_participant_persists_and_no_raw_mapping(self):
        r=registry()
        self.assertEqual(r.participant_id("opaque-sender-a"),"P1")
        self.assertEqual(r.participant_id("opaque-sender-b"),"P2")
        state=r.snapshot()
        r2=registry(state)
        self.assertEqual(r2.participant_id("opaque-sender-b"),"P2")
        self.assertEqual(r2.participant_id("opaque-sender-c"),"P3")
        self.assertNotIn("opaque-sender",json.dumps(state))
        another=ChatIdentityRegistry(key=KEY,scope="new-period")
        with self.assertRaises(ValueError):
            ChatIdentityRegistry(key=KEY,scope="new-period",state=state)
        self.assertEqual(another.participant_id("opaque-sender-b"),"P1")

    def test_entity_stable_across_blocks_even_local_e_id_changes(self):
        r=seeded(3)
        c1=block(("P1","דנה באה"))
        out,_,_,state=apply(c1,mention("M1","דנה","other_person","E9"),state=r)
        self.assertEqual(out["latest_messages"][0]["text"],"P3 באה")
        self.assertEqual(r.snapshot()["entities"],{})
        c2=block(("P2","אמרתי לדנה"))
        out,_,_,state2=apply(c2,mention("M1","דנה","other_person","E3"),state=registry(state))
        self.assertEqual(out["latest_messages"][0]["text"],"אמרתי ל־P3")
        self.assertEqual(state,state2)
        self.assertNotIn("דנה",json.dumps(state,ensure_ascii=False))

    def test_unified_namespace_single_allocation_sequence(self):
        r=registry()
        self.assertEqual(r.participant_id("opaque-sender-a"),"P1")
        self.assertEqual(r.entity_id(["דני"]),"P2")
        self.assertEqual(r.participant_id("opaque-sender-b"),"P3")
        self.assertEqual(r.entity_id(["דני","דני כהן"]),"P2")
        state=r.snapshot()
        self.assertNotIn("next_e",state)
        self.assertEqual(state["next_p"],4)
        r2=registry(state)
        self.assertEqual(r2.entity_id(["רוני"]),"P4")

    def test_sender_and_name_keys_may_share_one_label(self):
        r=registry()
        self.assertEqual(r.participant_id("opaque-sender-a"),"P1")
        state=r.snapshot()
        # A caller-side linkage: the name key adopts the sender's label.
        state["entities"][r.alias_hash("דנה")]="P1"
        r2=registry(state)
        self.assertEqual(r2.participant_id("opaque-sender-a"),"P1")
        self.assertEqual(r2.entity_id(["דנה"]),"P1")
        self.assertEqual(r2.entity_id(["רוני"]),"P2")

    def test_alias_hash_matches_entity_allocation(self):
        r=registry()
        self.assertEqual(r.alias_hash("דני"),r.alias_hash("דני"))
        self.assertNotEqual(r.alias_hash("דני"),r.alias_hash("דנה"))
        state=r.snapshot()
        state["entities"][r.alias_hash("דני")]="P7"
        state["next_p"]=8
        self.assertEqual(registry(state).entity_id(["דני"]),"P7")

    def test_period_scope(self):
        d=date(2026,12,22)
        self.assertNotEqual(period_scope("a","chat",d),period_scope("b","chat",d))
        self.assertNotEqual(period_scope("a","chat",d),period_scope("a","chat2",d))
        self.assertNotEqual(period_scope("a","chat",d),period_scope("a","chat",date.fromordinal(d.toordinal()+7)))

class IdentityPlanTests(unittest.TestCase):
    def test_sunlight_two_names_one_is_child(self):
        c=block(("P2","יש אור שמש בחדר. אור, שמש כבר הגיע?"),
                ("אור (monitored child)","כן, שמש פה"),child="אור")
        out,counts,gaps,_=apply(c,mention("M1","אור שמש","not_person"),
            mention("M1","אור","monitored_child",occurrence=2),
            mention("M1","שמש","participant","P1",occurrence=2),
            mention("M2","שמש","participant","P1"),roster={"P1":["שמש"]})
        self.assertEqual([m["text"] for m in out["latest_messages"]],
                         ["יש אור שמש בחדר. אור, P1 כבר הגיע?","כן, P1 פה"])
        self.assertEqual(counts["monitored_child"],1)
        self.assertFalse(gaps)
        self.assertEqual(out["context"],c["context"])

    def test_sunlight_both_other_names_are_participants(self):
        c=block(("P3","אור שמש חזק היום. אור, תגיד לשמש להגיע"))
        out,_,gaps,_=apply(c,mention("M1","אור שמש","not_person"),
            mention("M1","אור","participant","P1",2),
            mention("M1","שמש","participant","P2",2),
            roster={"P1":["אור"],"P2":["שמש"]})
        self.assertEqual(out["latest_messages"][0]["text"],
                         "אור שמש חזק היום. P1, תגיד ל־P2 להגיע")
        self.assertFalse(gaps)

    def test_sunlight_is_also_full_name(self):
        c=block(("P2","יש אור שמש בחצר. אור שמש, תבוא לפה"))
        out,_,gaps,_=apply(c,mention("M1","אור שמש","not_person"),
            mention("M1","אור שמש","participant","P1",2),roster={"P1":["אור שמש"]})
        self.assertEqual(out["latest_messages"][0]["text"],
                         "יש אור שמש בחצר. P1, תבוא לפה")
        self.assertFalse(gaps)

    def test_same_name_as_child_is_preserved_even_if_roster_matches(self):
        c=block(("P2","מיקה השנייה לא תגיע"))
        # Partial pseudonymization: the participant link whose surface is
        # the child's name is LOCALLY refused — the name stays verbatim,
        # nothing is staged, and the plan's other replacements still apply.
        app=apply_full(c,mention("M1","מיקה","participant","P1"),roster={"P1":["מיקה"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Would replace configured child name"),1)
        self.assertFalse(app.registry_state["entities"])
        app=apply_full(c,mention("M1","מיקה","ambiguous"),roster={"P1":["מיקה"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.counts["ambiguous"],1)
        # The preserved ambiguous mention is an unresolved name occurrence.
        self.assertEqual(len(app.unresolved_positions),1)

    def test_corroborated_full_prefixed_external_name_preserves_grammar(self):
        c=block(("P1","שלומי הגיע"),("P2","אמרתי לשלומי להישאר"))
        out,counts,gaps,state=apply(c,mention("M1","שלומי","other_person","E1"),
            mention("M2","לשלומי","other_person","E1"),state=seeded(3))
        self.assertEqual([m["text"] for m in out["latest_messages"]],
                         ["P3 הגיע","אמרתי ל־P3 להישאר"])
        self.assertEqual(counts["other_person"],2)
        self.assertFalse(gaps)
        self.assertEqual(len(state["entities"]),1)

    def test_prefixed_participant_uses_verified_roster(self):
        c=block(("P2","אמרתי לשלומי להגיע"))
        out,_,gaps,_=apply(c,mention("M1","לשלומי","participant","P1"),
                           roster={"P1":["שלומי"]})
        self.assertEqual(out["latest_messages"][0]["text"],"אמרתי ל־P1 להגיע")
        self.assertFalse(gaps)

    def test_genuine_initial_letter_is_not_stripped(self):
        c=block(("P2","ליאור הגיע"))
        out,_,gaps,_=apply(c,mention("M1","ליאור","participant","P1"),
                           roster={"P1":["ליאור"]})
        self.assertEqual(out["latest_messages"][0]["text"],"P1 הגיע")
        self.assertFalse(gaps)

    def test_link_sender_and_text_with_prefix_and_child_alias(self):
        c=block(("P1","אני הולך"),("P2","שלומי כועס. אמרתי לשלומי להירגע מיקוש"))
        out,counts,gaps,_=apply(c,mention("M2","שלומי","participant","P1"),
            mention("M2","שלומי","participant","P1",2),mention("M2","מיקוש","monitored_child"),
            roster={"P1":["שלומי"],"P2":["דנה"]})
        self.assertEqual(out["latest_messages"][1]["text"],"P1 כועס. אמרתי ל־P1 להירגע מיקוש")
        self.assertEqual(out["latest_messages"][0],c["latest_messages"][0])
        self.assertEqual(counts["participant"],2)
        self.assertFalse(gaps)

    def test_no_roster_no_guess(self):
        c=block(("P1","שלום"),("P2","שלומי בא"))
        app=apply_full(c,mention("M2","שלומי","participant","P1"))
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Participant link lacks unique roster match"),1)
        self.assertFalse(app.registry_state["entities"])
        out,_,_,_=apply(c,mention("M2","שלומי","other_person","E1"),state=seeded(3))
        self.assertEqual(out["latest_messages"][1]["text"],"P3 בא")

    def test_explicit_self_identification(self):
        c=block(("P1","קוראים לי שלומי"),("P2","שלומי בא"))
        out,_,_,_=apply(c,mention("M1","שלומי","participant","P1",evidence="M1"),
                        mention("M2","שלומי","participant","P1",evidence="M1"))
        self.assertEqual(out["latest_messages"][1]["text"],"P1 בא")
        app=apply_full(c,mention("M2","שלומי","participant","P2",evidence="M1"))
        # The evidence message is not P2's own self-identification: the
        # link is refused locally and the name stays verbatim.
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Participant link lacks explicit sender self-identification"),1)

    def test_expressive_participant_full_span_and_prefix(self):
        c=block(("P2","רוניייי מזל טוב! אמרתי לרונייי להגיע"))
        out,counts,gaps,_=apply(c,mention("M1","רוניייי","participant","P1"),
            mention("M1","לרונייי","participant","P1"),roster={"P1":["רוני"]})
        self.assertEqual(out["latest_messages"][0]["text"],"P1 מזל טוב! אמרתי ל־P1 להגיע")
        self.assertEqual(counts["participant"],2)
        self.assertFalse(gaps)

    def test_expressive_coverage_if_omitted(self):
        c=block(("P2","מזל טוב רוניייי"))
        _,_,gaps,_=apply(c,roster={"P1":["רוני"]})
        self.assertEqual(len(gaps),1)

    def test_expressive_child_must_not_be_replaced(self):
        c=block(("P2","אמרתי לרוניייי להגיע"),child="רוני")
        for role,entity,roster in [("other_person","E1",{}),
                                   ("participant","P1",{"P1":["רוני"]})]:
            with self.subTest(role=role):
                # Child protection is a LOCAL refusal: the expressive child
                # alias stays verbatim, nothing is staged.
                app=apply_full(c,mention("M1","לרוניייי",role,entity),roster=roster)
                self.assertEqual(app.conversation,c)
                self.assertEqual(app.refusals.get("Would replace configured child name"),1)
                self.assertFalse(app.registry_state["entities"])
        out,_,gaps,_=apply(c,mention("M1","רוניייי","monitored_child"))
        self.assertEqual(out,c)
        self.assertFalse(gaps)

    def test_exact_child_name_with_prefix_and_no_roster(self):
        c=block(("P2","אמרתי ליובל להגיע. יובל, אתה בא?"),child="יובל")
        out,counts,gaps,_=apply(c,mention("M1","יובל","monitored_child"),
            mention("M1","יובל","monitored_child",occurrence=2))
        self.assertEqual(out,c)
        self.assertEqual(counts["monitored_child"],2)
        self.assertEqual(counts["ambiguous"],0)
        self.assertFalse(gaps)

    def test_exact_child_name_ordinary_word_and_address(self):
        c=block(("P2","גל גדול הגיע לחוף. גל, תבוא"),child="גל")
        out,counts,gaps,_=apply(c,mention("M1","גל","not_person"),
            mention("M1","גל","monitored_child",occurrence=2))
        self.assertEqual(out,c)
        self.assertEqual(counts["not_person"],1)
        self.assertEqual(counts["monitored_child"],1)
        self.assertFalse(gaps)

    def test_exact_child_collision_remains_ambiguous(self):
        c=block(("P2","יובל מגיע"),child="יובל")
        out,counts,gaps,_=apply(c,mention("M1","יובל","ambiguous"),
            roster={"P1":["יובל"]})
        self.assertEqual(out,c)
        self.assertEqual(counts["ambiguous"],1)
        # The preserved ambiguous mention is an unresolved name occurrence
        # (partial telemetry), never a block.
        self.assertEqual(len(gaps),1)

    def test_expressive_alias_collision_not_linked(self):
        c=block(("P3","רוניייי הגיע"))
        # Not uniquely matching: refused locally, the name stays verbatim.
        app=apply_full(c,mention("M1","רוניייי","participant","P1"),
                  roster={"P1":["רוני"],"P2":["רוניי"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Participant link lacks unique roster match"),1)

    def test_no_fuzzy_similar_name_link(self):
        c=block(("P2","רונית הגיעה"))
        app=apply_full(c,mention("M1","רונית","participant","P1"),roster={"P1":["רוני"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Participant link lacks unique roster match"),1)

    def test_ordinal_not_person_closes_coverage(self):
        c=block(("P2","בעיקר את הגדודון השני"))
        out,counts,gaps,_=apply(c,mention("M1","שני","not_person"),roster={"P1":["שני"]})
        self.assertEqual(out,c)
        self.assertEqual(counts["not_person"],1)
        self.assertFalse(gaps)

    def test_fictional_character_preserved_next_to_real_participant(self):
        c=block(("P2","דנה את פחדת מאליס בארץ הפלאות"))
        out,_,gaps,_=apply(c,mention("M1","דנה","participant","P1"),
            mention("M1","אליס","not_person"),roster={"P1":["דנה"]})
        self.assertEqual(out["latest_messages"][0]["text"],"P1 את פחדת מאליס בארץ הפלאות")
        self.assertFalse(gaps)

    def test_same_name_roster_collision_rejected(self):
        c=block(("P1","שלומי בא"))
        # A roster alias shared by several participants never guesses one:
        # the mention is refused and the name stays verbatim.
        app=apply_full(c,mention("M1","שלומי","participant","P1"),roster={"P1":["שלומי"],"P2":["שלומי"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Participant link lacks unique roster match"),1)

    def test_same_name_unresolved_link_uses_fresh_p_and_verified_full_names_use_p(self):
        roster={"P1":["שלומי","שלומי כהן"],"P2":["שלומי","שלומי לוי"]}
        c=block(("P3","שלומי בא"),("P3","שלומי כהן בא, שלומי לוי לא מגיע"))
        out,_,_,_=apply(c,mention("M1","שלומי","other_person","E1"),
                        mention("M2","שלומי כהן","participant","P1"),
                        mention("M2","שלומי לוי","participant","P2"),roster=roster,
                        state=seeded(4))
        self.assertEqual(out["latest_messages"][0]["text"],"P4 בא")
        self.assertEqual(out["latest_messages"][1]["text"],"P1 בא, P2 לא מגיע")

    def test_new_entity_label_colliding_with_roster_participant_refused(self):
        roster={"P1":["שלומי"]}
        c=block(("P2","דנה באה"))
        with self.assertRaisesRegex(IdentityPlanError,"collides"):
            apply(c,mention("M1","דנה","other_person","E1"),roster=roster)

    def test_alternatives_token_between_two_participants(self):
        roster={"P1":["שלומי"],"P3":["שלומי"]}
        c=block(("P2","שלומי בא? אמרתי לשלומי להגיע"))
        out,counts,gaps,_=apply(c,
            mention("M1","שלומי","ambiguous",
                    alternatives=["P1","P3"]),
            mention("M1","לשלומי","ambiguous",occurrence=1,
                    alternatives=["P1","P3"]),roster=roster)
        self.assertEqual(out["latest_messages"][0]["text"],
                         "P1/P3 בא? אמרתי P1/P3 להגיע")
        self.assertEqual(counts["alternatives"],2)
        self.assertEqual(counts["ambiguous"],0)
        self.assertFalse(gaps)

    def test_alternatives_token_between_three_participants_sorted(self):
        roster={"P7":["רוני"],"P3":["רוני"],"P1":["רוני"]}
        c=block(("P9","רוני בא"))
        out,_,_,_=apply(c,mention("M1","רוני","ambiguous",
                                  alternatives=["P7","P1","P3"]),roster=roster)
        self.assertEqual(out["latest_messages"][0]["text"],"P1/P3/P7 בא")

    def test_alternatives_token_with_monitored_child_first(self):
        roster={"P3":["מיקה"]}
        c=block(("P2","מיקה באה"),child="מיקה")
        out,counts,_,_=apply(c,mention("M1","מיקה","ambiguous",
                                       alternatives=["P3","monitored_child"]),
                             roster=roster)
        self.assertEqual(out["latest_messages"][0]["text"],"monitored_child/P3 באה")
        self.assertEqual(counts["alternatives"],1)

    def test_alternatives_validation_rejects_unsupported_values(self):
        roster={"P1":["שלומי"],"P3":["שלומי"]}
        c=block(("P2","שלומי בא"))
        for alternatives in (["P1"], ["P1", "P9"], ["P1", "P1"],
                              ["P1", "monitored_child"], ["P4", "P5"]):
            with self.subTest(alternatives=alternatives):
                # Unsupported alternatives are refused locally: the name
                # stays verbatim (a partial outcome), never a rejection.
                app=apply_full(c,mention("M1","שלומי","ambiguous",
                                alternatives=alternatives),roster=roster)
                self.assertEqual(app.conversation,c)
                self.assertTrue(app.refusals)
                self.assertIn(next(iter(app.refusals)),
                        ("Unsupported alternative identities",
                         "Alternative identities lack surface support"))
        app=apply_full(c,mention("M1","שלומי","participant","P1",
                        alternatives=["P1","P3"]),roster={"P1":["שלומי"]})
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Alternatives require an ambiguous mention"),1)

    def test_child_protection_and_unknown_id(self):
        c=block(("P1","מיקה ושלומי באו"))
        app=apply_full(c,mention("M1","מיקה","other_person","E1"))
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Would replace configured child name"),1)
        app=apply_full(c,mention("M1","שלומי","participant","P9"))
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get("Unknown P participant"),1)

    def test_homonym_and_missed_repeat(self):
        c=block(("P1","אור השמש. אור הגיע. אור חזר."))
        out,_,gaps,_=apply(c,mention("M1","אור","not_person"),
                           mention("M1","אור","participant","P1",2),roster={"P1":["אור"]})
        self.assertEqual(out["latest_messages"][0]["text"],"אור השמש. P1 הגיע. אור חזר.")
        self.assertEqual(len(gaps),1)

    def test_distinct_people_sharing_same_name_rejected_without_mutation(self):
        r=registry()
        c=block(("P1","דנה א ודנה ב"))
        app=apply_full(c,mention("M1","דנה","other_person","E1"),
                    mention("M1","דנה","other_person","E2",2),state=r)
        # Distinct same-name people are never merged: both mentions are
        # refused, the names stay verbatim, and the registry is untouched.
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.refusals.get(
            "Distinct entities share a name; cannot establish durable identity"),2)
        self.assertEqual(r.snapshot()["entities"],{})

    def test_roster_coverage_when_no_mention_detected(self):
        c=block(("P2","שלומי כועס"))
        _,_,gaps,_=apply(c,roster={"P1":["שלומי"]})
        self.assertEqual(len(gaps),1)

class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_repair_bad_link_and_return_state(self):
        c=block(("P1","שלומי הגיע"),("P2","שלומי כועס"))
        bad=IdentityPlan(mentions=[mention("M1","שלומי","participant","P2")])
        good=IdentityPlan(mentions=[mention("M1","שלומי","participant","P1"),
                                    mention("M2","שלומי","participant","P1")])
        class Provider:
            def __init__(self):
                self.calls=[]
            async def complete_structured(self,**kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(model="small",decision=bad if len(self.calls)==1 else good,
                                       input_tokens=10,output_tokens=5,
                                       cached_input_tokens=0 if len(self.calls)==1 else 8,
                                       cache_write_tokens=8 if len(self.calls)==1 else 0)
        p=Provider()
        result=await IdentityPseudonymizer(p,model="small").pseudonymize(c,roster={"P1":["שלומי"]},registry=registry())
        self.assertEqual(result.status,"ready")
        self.assertEqual(result.calls,2)
        self.assertEqual(result.input_tokens,20)
        self.assertEqual(result.cached_input_tokens,8)
        self.assertEqual(result.cache_write_tokens,8)
        self.assertIsNone(result.plan)
        self.assertIn("validation_feedback",json.loads(p.calls[1]["data"]))
        self.assertEqual(result.conversation["latest_messages"][1]["text"],"P1 כועס")

    async def test_model_deadline_excludes_semaphore_queue_wait(self):
        """Phase 2E production-shape replay finding: a batch with many
        chats fans out concurrent pseudonymize calls that queue on the
        service semaphore; the model deadline must bound the MODEL WORK,
        never the queue wait — the old deadline-inside-semaphore ordering
        starved the queue tail with spurious deadline_exceeded holds
        (measured: one 60-message multi-chat batch produced 78 of them)."""
        c=block(("P1","שלומי הגיע"))
        class Provider:
            def __init__(self):
                self.calls=0
            async def complete_structured(self,**kwargs):
                self.calls+=1
                await asyncio.sleep(0.3)
                return SimpleNamespace(model="small",decision=IdentityPlan(mentions=[]),
                                       input_tokens=10,output_tokens=5)
        rz=IdentityPseudonymizer(Provider(),model="small",
                                 timeout_seconds=0.5,max_concurrency=1)
        first=asyncio.create_task(rz.pseudonymize(c,roster={},registry=registry()))
        await asyncio.sleep(0.05)   # the first call now holds the only slot
        second=asyncio.create_task(rz.pseudonymize(c,roster={},registry=registry()))
        r1=await first
        r2=await second
        self.assertEqual(r1.status,"ready")
        # The second call queued ~0.3 s (longer than a bare slice of its
        # 0.5 s deadline) yet succeeded: its deadline starts only after
        # semaphore acquisition, so the queue wait cannot starve it.
        self.assertEqual(r2.status,"ready",r2.failure_code)


class MonitoredChildAliasEnvelopeTests(unittest.TestCase):
    """The supported structured input contract for known child aliases."""

    def _block(self, aliases, child="מיקה"):
        context = {"chat_type": "group", "monitored_child_name": child}
        if aliases is not None:
            context["monitored_child_aliases"] = aliases
        return {"context": context, "previous_messages": [],
                "latest_messages": [{"id": "M1", "sender": "P1",
                                     "text": "מיקוש, את באה?"}]}

    def test_aliases_are_accepted_data(self):
        from guardmyteen_ai.name_pseudonymizer import _validate_envelope
        _validate_envelope(self._block(["מיקוש", "מיקמק"]), 70, 1_500_000)

    def test_alias_validation_rejects_malformed_values(self):
        from guardmyteen_ai.name_pseudonymizer import _validate_envelope
        for bad in ([""], ["   "], ["x" * 129], "מיקוש", [123],
                    ["a"] * 17, ["מיקה"]):
            with self.assertRaises(ValueError):
                _validate_envelope(self._block(bad), 70, 1_500_000)

    def test_alias_envelope_flows_to_the_detector_payload(self):
        import asyncio
        from guardmyteen_ai.identity_pseudonymizer import IdentityPseudonymizer

        captured = {}

        class Provider:
            async def complete_structured(self, *, prompt, data,
                                          decision_type, schema_name):
                captured["prompt"] = prompt
                captured["data"] = data
                return SimpleNamespace(
                    decision=IdentityPlan(mentions=[]),
                    model="m", input_tokens=1, output_tokens=1)

        conversation = self._block(["מיקוש", "מיקמק"])
        result = asyncio.run(IdentityPseudonymizer(
            Provider(), model="m").pseudonymize(
                conversation, roster={}, registry=registry()))
        self.assertIn("monitored_child_aliases", captured["data"])
        self.assertIn("מיקוש", captured["data"])
        self.assertIn("known nicknames", captured["prompt"])
        self.assertIn("same-name collision", captured["prompt"])
        self.assertEqual(result.status, "ready")


class HistoricalAliasCandidatesTests(unittest.TestCase):
    """Persisted historical alias candidates (alias-hash → labels) join
    the deterministic candidate set: an ambiguity between historical
    participants becomes an explicit alternative token — never a new
    identity, never a guessed resolution."""

    def _historical(self, registry, names):
        return {registry.alias_hash(name): labels for name, labels in names.items()}

    def test_historical_candidates_between_two_participants(self):
        r = registry()
        historical = self._historical(r, {"דנה": ["P1", "P3"]})
        c = block(("P9", "דנה באה"))
        out, counts, gaps, _ = apply(
            c,
            mention("M1", "דנה", "ambiguous", alternatives=["P1", "P3"]),
            roster={},
            state=r,
            historical=historical,
        )
        self.assertEqual(out["latest_messages"][0]["text"], "P1/P3 באה")
        self.assertEqual(counts["alternatives"], 1)
        self.assertEqual(counts["ambiguous"], 0)

    def test_historical_candidates_with_prefixed_surface(self):
        r = registry()
        historical = self._historical(r, {"דנה": ["P1", "P3"]})
        c = block(("P9", "אמרתי לדנה לבוא"))
        out, _, _, _ = apply(
            c,
            mention("M1", "לדנה", "ambiguous", alternatives=["P1", "P3"]),
            roster={},
            state=r,
            historical=historical,
        )
        self.assertEqual(out["latest_messages"][0]["text"], "אמרתי P1/P3 לבוא")

    def test_historical_candidates_including_monitored_child(self):
        r = registry()
        historical = self._historical(r, {"מיקה": ["P1"]})
        c = block(("P9", "מיקה באה"), child="מיקה")
        out, _, _, _ = apply(
            c,
            mention("M1", "מיקה", "ambiguous",
                    alternatives=["monitored_child", "P1"]),
            roster={},
            state=r,
            historical=historical,
        )
        self.assertEqual(out["latest_messages"][0]["text"], "monitored_child/P1 באה")

    def test_historical_candidates_reject_unsupported_and_incomplete(self):
        r = registry()
        historical = self._historical(r, {"דנה": ["P1", "P3"]})
        c = block(("P9", "דנה באה"))
        for alternatives in (["P1"], ["P1", "P3", "P7"], ["P1", "P9"]):
            app = apply_full(c, mention("M1", "דנה", "ambiguous",
                             alternatives=alternatives),
                  roster={}, state=r, historical=historical)
            # Unsupported/incomplete alternative sets are refused locally:
            # the name stays verbatim (partial), never a rejection.
            self.assertEqual(app.conversation, c)
            self.assertTrue(app.refusals)

    def test_without_historical_map_the_roster_rules_apply(self):
        r = registry()
        c = block(("P9", "דנה באה"))
        app = apply_full(c, mention("M1", "דנה", "ambiguous",
                            alternatives=["P1", "P3"]),
                            roster={}, state=r)
        # Without the historical map the alternatives are unsupported:
        # refused locally, the name stays verbatim (partial, never a block).
        self.assertEqual(app.conversation, c)
        self.assertTrue(app.refusals)


class StrictSchemaTests(unittest.TestCase):
    """The provider's strict structured-output contract (Phase 2D fix).

    The Responses endpoint rejects schemas that carry a ``default``
    keyword or omit any property from ``required``. identity-
    pseudonymization v4's ``IdentityMention.alternatives`` carries a
    Python default, so the emitted plan schema MUST be normalized
    before it is sent — pinned here so a future field can never again
    make every live detection call fail with ``invalid_json_schema``.
    """

    def test_identity_plan_schema_is_strict_valid(self):
        from guardmyteen_ai.providers.openai import _strict_schema

        schema = _strict_schema(IdentityPlan.model_json_schema())
        mention = schema["$defs"]["IdentityMention"]
        self.assertNotIn("default", json.dumps(schema))
        self.assertEqual(set(mention["required"]), set(mention["properties"]))
        # A no-op for conforming contracts: the Decision schema is unchanged.
        from guardmyteen_ai.contracts import Decision

        self.assertEqual(_strict_schema(Decision.model_json_schema()),
                         Decision.model_json_schema())

    def test_alternatives_field_survives_normalization(self):
        from guardmyteen_ai.providers.openai import _strict_schema

        schema = _strict_schema(IdentityPlan.model_json_schema())
        props = schema["$defs"]["IdentityMention"]["properties"]
        self.assertIn("alternatives", props)
        self.assertIn("alternatives", schema["$defs"]["IdentityMention"]["required"])
        # Validation still accepts an omitted alternatives (None default).
        plan = IdentityPlan.model_validate({"mentions": [
            {"message_id": "M1", "surface": "x", "occurrence": 1,
             "role": "ambiguous", "entity_id": None, "evidence_message_id": None}]})
        self.assertIsNone(plan.mentions[0].alternatives)


class PartialPseudonymizationTests(unittest.IsolatedAsyncioTestCase):
    """Phase 2E partial-pseudonymization policy: uncertainty about
    personal names never blocks the conversation — name-class validation
    failures are LOCAL refusals (the name stays verbatim, validated
    replacements apply independently), structural failures repair, and
    registry integrity stays fail-closed."""

    def test_conflicting_previous_entity_aliases_refused_locally(self):
        # An E-entity whose names map to TWO different prior labels
        # conflicts: its mentions are refused (the names stay verbatim)
        # while the independent replacement still applies.
        r = registry()
        r.entity_id(["דנה"])  # P1
        r.entity_id(["מיקי"])  # P2
        c = block(("P2", "דנה ומיקי ורוני באו"))
        app = apply_full(
            c,
            mention("M1", "דנה", "other_person", "E1"),
            mention("M1", "מיקי", "other_person", "E1", 1),
            mention("M1", "רוני", "other_person", "E2", 1),
            state=r,  # r.next_p is already 3 (above P1/P2)
        )
        # E1 would merge דנה (P1) and מיקי (P2): refused verbatim; רוני
        # allocates the next label above every participant.
        self.assertEqual(
            app.conversation["latest_messages"][0]["text"], "דנה ומיקי ו־P3 באו"
        )
        self.assertEqual(app.refusals.get("Conflicting previous entity aliases"), 2)
        self.assertEqual(app.counts["other_person"], 1)

    async def test_model_unavailable_is_unresolved_not_partial(self):
        # Provider failures stay unresolved (the CALLER's bounded-retry
        # fallback path decides) — never silently downgraded to partial.
        class Provider:
            async def complete_structured(self, **kwargs):
                raise RuntimeError("provider down")

        rz = IdentityPseudonymizer(Provider(), model="small")
        run = await rz.pseudonymize(
            block(("P2", "שלומי בא")), roster={"P1": ["שלומי"]}, registry=registry()
        )
        self.assertEqual(run.status, "unresolved")
        self.assertEqual(run.failure_code, "provider_error")
        self.assertIsNone(run.conversation)

    async def test_partial_result_contract_and_repair(self):
        # A plan whose participant link lacks self-ID evidence is refused
        # locally; the repair loop tries to fix it; the best (fewest
        # refusals) application wins — partial, never blocked.
        c = block(("P1", "קוראים לי שלומי"), ("P2", "שלומי בא"))
        bad = IdentityPlan(
            mentions=[mention("M2", "שלומי", "participant", "P2", evidence="M1")]
        )
        good = IdentityPlan(
            mentions=[
                mention("M1", "שלומי", "participant", "P1"),
                mention("M2", "שלומי", "participant", "P1"),
            ]
        )

        class Provider:
            def __init__(self):
                self.calls = 0

            async def complete_structured(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    model="small",
                    decision=bad if self.calls == 1 else good,
                    input_tokens=10,
                    output_tokens=5,
                )

        p = Provider()
        run = await IdentityPseudonymizer(p, model="small").pseudonymize(
            c, roster={"P1": ["שלומי"], "P2": ["דנה"]}, registry=registry()
        )
        self.assertEqual(run.status, "ready")
        self.assertFalse(run.partial)
        self.assertEqual(run.conversation["latest_messages"][1]["text"], "P1 בא")
        self.assertEqual(p.calls, 2)  # one refusal repair

        # When the repair cannot fix the refusal, the partial result
        # commits with the name verbatim and the refusal recorded.
        class AlwaysBad:
            async def complete_structured(self, **kwargs):
                return SimpleNamespace(
                    model="small", decision=bad, input_tokens=10, output_tokens=5
                )

        run = await IdentityPseudonymizer(AlwaysBad(), model="small").pseudonymize(
            c, roster={"P1": ["שלומי"], "P2": ["דנה"]}, registry=registry()
        )
        self.assertEqual(run.status, "ready")
        self.assertTrue(run.partial)
        self.assertEqual(
            run.conversation["latest_messages"][1]["text"], "שלומי בא"
        )
        self.assertEqual(
            run.refusals.get(
                "Participant link lacks explicit sender self-identification"
            ),
            1,
        )
        self.assertTrue(run.coverage_candidates)

    async def test_structural_failure_exhaustion_keeps_earlier_partial(self):
        # A later repair attempt that is structurally malformed does not
        # discard an earlier valid (possibly partial) application.
        c = block(("P2", "שלומי בא"))
        ok = IdentityPlan(mentions=[mention("M1", "שלומי", "participant", "P1")])
        broken = IdentityPlan(
            mentions=[mention("M9", "שלומי", "participant", "P1")]
        )

        class Provider:
            def __init__(self):
                self.calls = 0

            async def complete_structured(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    model="small",
                    decision=ok if self.calls == 1 else broken,
                    input_tokens=10,
                    output_tokens=5,
                )

        p = Provider()
        run = await IdentityPseudonymizer(p, model="small").pseudonymize(
            c, roster={"P1": ["שלומי"]}, registry=registry()
        )
        self.assertEqual(run.status, "ready")
        self.assertEqual(run.conversation["latest_messages"][0]["text"], "P1 בא")


class ImmutableContextAnchorTests(unittest.TestCase):
    """Read-only previous-context contract (the runtime root cause of
    Echo's immutable_context_violation): apply_identity_plan validated
    mention IDs against the COMBINED previous+latest collection, so a
    model-generated mention anchored to an immutable context message
    could rewrite previously pseudonymized text and allocate registry
    labels for names in committed history. Previous messages and context
    are read-only; plans may use them as evidence only; transformations
    apply exclusively to latest_messages; invalid anchors are local
    refusals under the partial-pseudonymization policy, never relocations."""

    def test_mixed_plan_latest_applies_and_context_anchor_refused(self):
        c=context_block((("P2","דנה באה אתמול"),("P1","P1 כאן")),("P2","דנה שוב פה"))
        app=apply_full(c,mention("M1","דנה","participant","P2"),
                            mention("M3","דנה","participant","P2"),
                       roster={"P1":["שלומי"],"P2":["דנה"]})
        # The committed window is byte-identical; only latest changes.
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(app.conversation["context"],c["context"])
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"P2 שוב פה")
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(app.counts["participant"],1)
        # The refused context anchor leaves its name occurrence verbatim
        # and reports the position (partial telemetry, never a block).
        self.assertIn(("M1",0,3),app.unresolved_positions)

    def test_context_anchored_external_entity_allocates_nothing(self):
        c=context_block((("P2","רונית הגיעה"),),("P2","מי עוד בא?"))
        r=registry()
        before=r.snapshot()
        app=apply_full(c,mention("M1","רונית","other_person","E1"),
                       roster={},state=r)
        self.assertEqual(app.conversation,c)
        # No unauthorized registry change: nothing staged, allocated or mutated.
        self.assertEqual(app.registry_state,before)
        self.assertEqual(r.snapshot(),before)
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(app.counts["other_person"],0)
        self.assertEqual(app.unresolved_positions,(("M1",0,5),))

    def test_repeated_reference_reuses_previously_assigned_label(self):
        r=registry()
        self.assertEqual(r.entity_id(["רונית"]),"P1")  # assigned in an earlier window
        c=context_block((("P2","רונית הגיעה"),),("P2","רונית שוב פה"))
        app=apply_full(c,mention("M1","רונית","other_person","E1"),
                            mention("M2","רונית","other_person","E1"),
                       roster={},state=r)
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        # The latest mention reuses the previously assigned label; the
        # context-anchored duplicate neither consumes nor corrupts it.
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"P1 שוב פה")
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(app.registry_state,r.snapshot())

    def test_previous_message_evidence_supports_latest_link(self):
        # Previous messages remain legitimate EVIDENCE: a self-identification
        # in committed history links a latest mention (with the corroborated
        # Hebrew prefix preserved) while the context-anchored mention of the
        # same name is itself refused and never applied.
        c=context_block((("P1","קוראים לי שלומי"),),("P2","אמרתי לשלומי להגיע"))
        app=apply_full(c,mention("M1","שלומי","participant","P1"),
                            mention("M2","לשלומי","participant","P1",evidence="M1"),
                       roster={})
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"אמרתי ל־P1 להגיע")
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(app.counts["participant"],1)

    def test_sender_identity_continuity_across_the_window(self):
        # A participant who only sent a previous message stays a valid
        # link target (identity continuity), and sender fields never change.
        c=context_block((("P7","קוראים לי דנה"),),("P2","דנה באה"))
        app=apply_full(c,mention("M2","דנה","participant","P7",evidence="M1"),
                       roster={})
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(app.conversation["latest_messages"][0]["sender"],"P2")
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"P7 באה")
        self.assertEqual(app.refusals,{})

    def test_aggressive_context_plan_leaves_envelope_untouched(self):
        c=context_block((("P2","דנה באה"),("P3","מיקה שאלה"),("P1","שלומי הגיע")),
                        ("P2","דנה שוב פה"))
        roster={"P1":["שלומי"],"P2":["דנה"],"P3":["מיקה"]}
        app=apply_full(c,mention("M1","דנה","participant","P2"),
                            mention("M2","מיקה","ambiguous"),
                            mention("M3","שלומי","participant","P1"),
                            mention("M4","דנה","participant","P2"),roster=roster)
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(app.conversation["context"],c["context"])
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"P2 שוב פה")
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),3)
        self.assertEqual(app.counts["participant"],1)

    def test_registry_integrity_with_context_anchors_only(self):
        c=context_block((("P2","רונית ואלון באו"),),("P2","מי?"))
        r=seeded(9)
        before=r.snapshot()
        app=apply_full(c,mention("M1","רונית","other_person","E1"),
                            mention("M1","אלון","other_person","E2"),
                       roster={},state=r)
        self.assertEqual(app.conversation,c)
        self.assertEqual(app.registry_state,before)
        self.assertEqual(r.snapshot(),before)
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),2)
        self.assertEqual(app.counts["other_person"],0)
        self.assertEqual(app.registry_state["next_p"],9)

    def test_unknown_message_stays_structural_context_anchor_is_local(self):
        c=context_block((("P2","דנה באה"),),("P2","דנה שוב פה"))
        roster={"P2":["דנה"]}
        # A hallucinated message ID remains a plan-level structural failure.
        with self.assertRaisesRegex(IdentityPlanError,"Unknown mention message"):
            apply(c,mention("M9","דנה","participant","P2"),roster=roster)
        # A context anchor whose surface/occurrence cannot even be located
        # in the immutable text is still handled LOCALLY, never structural,
        # and never contributes its own unresolved position (the roster
        # coverage gaps for the uncovered name are separate telemetry).
        for bad in (mention("M1","אינקיימת","participant","P2"),
                    mention("M1","דנה","participant","P2",occurrence=7)):
            with self.subTest(bad=bad):
                app=apply_full(c,bad,roster=roster)
                self.assertEqual(app.conversation,c)
                self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
                self.assertEqual(app.unresolved_positions,(("M1",0,3),("M2",0,3)))
        # Overlapping/duplicate LATEST mentions remain structural.
        with self.assertRaisesRegex(IdentityPlanError,"Overlapping"):
            apply(block(("P2","דנה באה")),mention("M1","דנה","participant","P2"),
                  mention("M1","דנה","participant","P2"),roster=roster)

    def test_ambiguous_context_mention_refused_not_preserved(self):
        c=context_block((("P2","דנה או לא דנה?"),),("P2","שאלתי את דנה"),child="מיקה")
        roster={"P1":["דנה"],"P3":["דנה"]}
        app=apply_full(c,mention("M1","דנה","ambiguous",
                                 alternatives=["P1","P3"]),
                            mention("M2","דנה","ambiguous",
                                    alternatives=["P1","P3"]),roster=roster)
        # The context-anchored ambiguity is refused as an anchor (never an
        # alternatives token in committed text); the latest one resolves.
        self.assertEqual(app.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(app.conversation["latest_messages"][0]["text"],"שאלתי את P1/P3")
        self.assertEqual(app.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(app.counts["alternatives"],1)
        self.assertEqual(app.counts["ambiguous"],0)


class ImmutableContextRuntimeTests(unittest.IsolatedAsyncioTestCase):
    """End-to-end runtime behavior for model plans that anchor mentions to
    immutable context: partial by policy, repaired when the model corrects
    the anchors, and the committed window is never rewritten."""

    async def test_context_anchor_refusal_is_repaired_and_partial(self):
        c=context_block((("P2","דנה באה אתמול"),),("P2","דנה שוב פה"))
        anchored=IdentityPlan(mentions=[mention("M1","דנה","participant","P2"),
                                         mention("M2","דנה","participant","P2")])
        repaired=IdentityPlan(mentions=[mention("M2","דנה","participant","P2")])
        class Provider:
            def __init__(self):
                self.calls=[]
            async def complete_structured(self,**kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(model="small",
                    decision=anchored if len(self.calls)==1 else repaired,
                    input_tokens=10,output_tokens=5)
        p=Provider()
        run=await IdentityPseudonymizer(p,model="small").pseudonymize(
            c,roster={"P1":["שלומי"],"P2":["דנה"]},registry=registry())
        self.assertEqual(run.status,"ready")
        self.assertTrue(run.partial)
        self.assertEqual(run.refusals,{})
        self.assertEqual(run.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(run.conversation["latest_messages"][0]["text"],"P2 שוב פה")
        # The repair feedback names the immutable-context refusal so the
        # model can correct its plan (bounded repair loop, never a hold).
        feedback=json.loads(p.calls[1]["data"])["validation_feedback"]
        self.assertEqual(feedback["refused_mentions"],
                         [{"reason":"Mention anchored to immutable context","count":1}])

    async def test_unrepaired_context_anchor_commits_partial(self):
        c=context_block((("P2","דנה באה אתמול"),),("P2","דנה שוב פה"))
        anchored=IdentityPlan(mentions=[mention("M1","דנה","participant","P2"),
                                         mention("M2","דנה","participant","P2")])
        class AlwaysAnchors:
            async def complete_structured(self,**kwargs):
                return SimpleNamespace(model="small",decision=anchored,
                                       input_tokens=10,output_tokens=5)
        run=await IdentityPseudonymizer(AlwaysAnchors(),model="small").pseudonymize(
            c,roster={"P1":["שלומי"],"P2":["דנה"]},registry=registry())
        self.assertEqual(run.status,"ready")
        self.assertTrue(run.partial)
        self.assertEqual(run.calls,3)  # bounded repair attempts, best application wins
        self.assertEqual(run.refusals.get("Mention anchored to immutable context"),1)
        self.assertEqual(run.conversation["previous_messages"],c["previous_messages"])
        self.assertEqual(run.conversation["latest_messages"][0]["text"],"P2 שוב פה")
