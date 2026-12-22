"""Live synthetic identity-linking checks for v3. No production data."""
import argparse
import asyncio
from collections import Counter
import json
import os

from guardmyteen_ai.identity_pseudonymizer import ChatIdentityRegistry, IdentityPseudonymizer

KEY=b"synthetic-evaluation-key-not-production"

def fixture(cid, roster, rows, expected, child="מיקה"):
    return {"case_id":cid,"roster":roster,
            "conversation":{"context":{"chat_type":"group","monitored_child_name":child},
                            "previous_messages":[],
                            "latest_messages":[{"id":f"M{i}","sender":sender,"text":text}
                                               for i,(sender,text) in enumerate(rows,1)]},
            "texts":expected}

def fixtures():
    return [
        fixture("participant-link",{"P1":["שלומי"],"P2":["דנה"]},
                [("P1","אני הולך"),("P2","שלומי כועס. אמרתי לשלומי להירגע")],
                ["אני הולך","P1 כועס. אמרתי ל־P1 להירגע"]),
        fixture("child-nickname",{"P1":["שירה"]},
                [("P1","מיקוש, תבואי אליי"),("מיקה (monitored child)","מיקמק זה הכינוי שלי"),
                 ("P2","שירה כבר הגיעה")],
                ["מיקוש, תבואי אליי","מיקמק זה הכינוי שלי","P1 כבר הגיעה"]),
        fixture("no-roster-external",{},[("P1","שלומי הגיע"),("P2","אמרתי לשלומי להישאר")],
                ["E1 הגיע","אמרתי ל־E1 להישאר"]),
        fixture("explicit-self-id",{},[("P1","קוראים לי שלומי"),("P2","שלומי הגיע")],
                ["קוראים לי P1","P1 הגיע"]),
        fixture("homonym",{"P1":["אור"]},[("P2","אור השמש חזק. אור הגיע")],
                ["אור השמש חזק. P1 הגיע"]),
        fixture("word-boundary",{"P2":["דנה"]},[("P1","יש סדנה מחר. דנה תגיע?"),
                                               ("P3","אמרתי לדנה לבוא")],
                ["יש סדנה מחר. P2 תגיע?","אמרתי ל־P2 לבוא"]),
        fixture("same-name-ambiguous",{"P1":["שלומי"],"P2":["שלומי"]},
                [("P3","שלומי אמר שיגיע")],["E1 אמר שיגיע"]),
        fixture("same-name-distinct-verified-aliases",
                {"P1":["שלומי","שלומי כהן"],"P2":["שלומי","שלומי לוי"]},
                [("P3","שלומי כהן בא, שלומי לוי לא מגיע")],
                ["P1 בא, P2 לא מגיע"]),
        fixture("distinct-external",{},[("P1","אלון ורונית הגיעו"),("P2","דיברתי עם אלון")],
                None),  # verify distinct IDs and consistent re-reference below
    ]

def score(f,result):
    if result.conversation is None:
        return False
    actual=[m["text"] for m in result.conversation["latest_messages"]]
    if f["texts"] is not None:
        return actual==f["texts"] and result.status=="ready"
    import re
    first=re.findall(r"E[1-9][0-9]*",actual[0])
    second=re.findall(r"E[1-9][0-9]*",actual[1])
    return result.status=="ready" and len(first)==2 and first[0]!=first[1] and second==[first[0]]

async def run(provider,model):
    detector=IdentityPseudonymizer(provider,model=model)
    totals=Counter()
    for f in fixtures():
        r=ChatIdentityRegistry(key=KEY,scope=f["case_id"])
        result=await detector.pseudonymize(f["conversation"],roster=f["roster"],
                                          registry=r,include_plan=True)
        passed=score(f,result)
        totals["passed" if passed else "failed"]+=1
        totals["calls"]+=result.calls
        totals["coverage_candidates"]+=len(result.coverage_candidates)
        print(f["case_id"],"PASS" if passed else "FAIL",result.status,
              result.counts,"calls",result.calls,flush=True)
        if not passed:
            print("  expected:",f["texts"])
            print("  actual:",[m["text"] for m in result.conversation["latest_messages"]]
                  if result.conversation else result.failure_code)
            print("  detection plan:",result.plan.model_dump_json() if result.plan else None)
    print(json.dumps(dict(totals),indent=2))
    return 2 if totals["failed"] else 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if args.dry_run:
        print(f"{len(fixtures())} synthetic identity fixtures; no provider calls")
        return 0
    import httpx
    from guardmyteen_ai.providers.openai import OpenAIProvider
    model=os.getenv("PSEUDONYMIZATION_MODEL")
    key=os.getenv("OPENAI_API_KEY")
    if not model or not key:
        p.error("Set PSEUDONYMIZATION_MODEL and OPENAI_API_KEY locally")
    async def live():
        async with httpx.AsyncClient(timeout=90) as client:
            return await run(OpenAIProvider(client,api_key=key,model=model),model)
    return asyncio.run(live())

if __name__=="__main__":
    raise SystemExit(main())
