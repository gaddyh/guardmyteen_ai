import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy

from experiments.replay_waha_identity_batches import (
    ReplayStore, ReferenceDetector, HeldBatch, decode_batch, replay,
)
from guardmyteen_ai.identity_pseudonymizer import (
    IdentityMention, IdentityPlan, IdentityRun, apply_identity_plan,
)

SESSIONS = {"test-s1": {"child_key": "test-c1", "child_name": "מיקה"},
            "test-s2": {"child_key": "test-c2", "child_name": "נועה"}}


def message(id, session="test-s1", sender="99001@lid", name="דנה", text="אני פה"):
    data = json.dumps({"Info": {"Chat": "99002@g.us", "Sender": sender,
                               "PushName": name, "IsGroup": True, "IsFromMe": False},
                       "Message": {"conversation": text}, "SourceWebMsg": None})
    return {"session":session,"id":id,"jid":"99002@g.us","timestamp":"2026-01-05T08:00:00+00:00",
            "from_me":0,"is_real":1,"data":data,"sha256":hashlib.sha256(data.encode()).hexdigest(),
            "seq":1,"first_seen_at":1767600000}


def batch(*messages, id="b1"):
    return {"batch_id":id,"sent_at":1767600000,"bytes":0,"messages":list(messages)}


def expected(sender="P1", text="אני פה", mentions=None):
    return {"sender":sender,"text":text,"mentions":mentions or []}


class WahaReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_restart_retry_and_child_scope_isolation(self):
        batches=[batch(message("m1")),
                 batch(message("m2",sender="99003@lid",name="שירה",text="דנה באה"),id="b2"),
                 batch(message("m3",session="test-s2",sender="99003@lid",name="שירה"),id="b3")]
        gold={"m1":expected(),"m2":expected("P2","P1 באה",
              [dict(surface="דנה",occurrence=1,role="participant",entity_id="P1",evidence_message_id=None)]),
              "m3":expected()}
        fixture={"batches":batches,"expected":gold,"sessions":SESSIONS}
        with tempfile.TemporaryDirectory() as t:
            result=await replay(fixture,Path(t)/"test.sqlite",ReferenceDetector(fixture))
        self.assertEqual(result["inserted"],3)
        self.assertEqual(result["retry_checks"],6)
        self.assertEqual(result["revision_checks"],1)
        self.assertEqual(result["scopes"],2)

    async def test_review_in_second_chat_is_atomic(self):
        b=batch(message("m1"),message("m2",session="test-s2"))
        fixture={"batches":[b],"expected":{"m1":expected(),"m2":expected()}}
        reference=ReferenceDetector(fixture)
        class ReviewSecond:
            calls=0
            async def pseudonymize(self,conversation,*,roster,registry):
                self.calls+=1
                payload=json.dumps([conversation,roster])
                # No WAHA identifiers or chat IDs reach the detector.
                for secret in ("99001@lid","99002@g.us","test-s1","test-s2","test-c1","test-c2"):
                    assert secret not in payload
                if self.calls==2:
                    return IdentityRun("review_required",conversation=conversation)
                return await reference.pseudonymize(conversation,roster=roster,registry=registry)
        with tempfile.TemporaryDirectory() as t:
            store=ReplayStore(Path(t)/"test.sqlite")
            try:
                before=store.snapshot()
                with self.assertRaisesRegex(HeldBatch,"review_required"):
                    await store.ingest(b,SESSIONS,ReviewSecond())
                self.assertEqual(store.snapshot(),before)
                result=await store.ingest(b,SESSIONS,reference)
                self.assertEqual(result["inserted"],2)
            finally:
                store.close()

    async def test_immutable_context_and_provider_failure(self):
        b1=batch(message("m1")); b2=batch(message("m2",text="כן"),id="b2")
        fixture={"batches":[b1,b2],"expected":{"m1":expected(),"m2":expected(text="כן")}}
        reference=ReferenceDetector(fixture)
        class BadContext:
            async def pseudonymize(self,conversation,*,roster,registry):
                r=await reference.pseudonymize(conversation,roster=roster,registry=registry)
                changed=deepcopy(r.conversation)
                changed["previous_messages"][0]["text"]="changed"
                return IdentityRun("ready",conversation=changed,registry_state=r.registry_state)
        class Unresolved:
            async def pseudonymize(self,*args,**kwargs):
                return IdentityRun("unresolved")
        with tempfile.TemporaryDirectory() as t:
            store=ReplayStore(Path(t)/"test.sqlite")
            try:
                await store.ingest(b1,SESSIONS,reference)
                before=store.snapshot()
                for detector in (BadContext(),Unresolved()):
                    with self.assertRaises(HeldBatch):
                        await store.ingest(b2,SESSIONS,detector)
                    self.assertEqual(store.snapshot(),before)
            finally:
                store.close()

    async def test_context_anchored_model_plan_never_holds_the_batch(self):
        """The immutable_context_violation plan class end-to-end: a model
        anchoring an extra other_person mention to the ALREADY-COMMITTED
        previous window must ingest without a hold — the runtime refuses
        the anchor locally (Echo's strict immutability check stays in
        place and now cannot be tripped by a model plan)."""
        b1=batch(message("m1",text="נוע שאלה"))          # committed verbatim (no plan)
        b2=batch(message("m2",sender="99003@lid",name="שירה",text="דנה באה"),id="b2")
        fixture={"batches":[b1,b2],"expected":{
            "m1":expected("P1","נוע שאלה"),
            "m2":expected("P2","P1 באה",
                  [dict(surface="דנה",occurrence=1,role="participant",
                        entity_id="P1",evidence_message_id=None)])},
            "sessions":SESSIONS}
        reference=ReferenceDetector(fixture)
        class ContextAnchoring:
            """Adds one context-anchored mention per immutable message."""
            def __init__(self,plans):
                self.plans=plans
            async def pseudonymize(self,conversation,*,roster,registry):
                mentions=[IdentityMention(message_id=m["id"],**row)
                          for m in conversation["latest_messages"]
                          for row in self.plans[(m["sender"],m["text"])]]
                for m in conversation["previous_messages"]:
                    mentions.append(IdentityMention(message_id=m["id"],surface="נוע",
                        occurrence=1,role="other_person",entity_id="E1",
                        evidence_message_id=None))
                app=apply_identity_plan(conversation,IdentityPlan(mentions=mentions),
                                        roster=roster,registry=registry)
                return IdentityRun("ready",conversation=app.conversation,
                                   registry_state=app.registry_state,counts=app.counts,
                                   coverage_candidates=app.unresolved_positions,calls=0,
                                   partial=bool(app.refusals),refusals=dict(app.refusals))
        with tempfile.TemporaryDirectory() as t:
            result=await replay(fixture,Path(t)/"test.sqlite",
                                ContextAnchoring(reference.plans))
        self.assertEqual(result["inserted"],2)
        self.assertEqual(result["retry_checks"],4)

    def test_wire_hash_and_direction_validation(self):
        m=message("m1")
        self.assertEqual(decode_batch(batch(m))[0]["text"],"אני פה")
        with self.assertRaisesRegex(ValueError,"sha256"):
            decode_batch(batch(dict(m,sha256="0"*64)))
        with self.assertRaisesRegex(ValueError,"identity"):
            decode_batch(batch(dict(m,from_me=1)))
