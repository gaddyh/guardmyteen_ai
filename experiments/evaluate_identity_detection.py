"""Live synthetic identity-linking checks for v3. No production data."""
import argparse
import asyncio
from collections import Counter
import json
import os

from guardmyteen_ai.identity_pseudonymizer import ChatIdentityRegistry, IdentityPseudonymizer

KEY=b"synthetic-evaluation-key-not-production"

def fixture(cid, roster, rows, expected, child="מיקה", *, status="ready", min_roles=None):
    return {"case_id":cid,"roster":roster,
            "conversation":{"context":{"chat_type":"group","monitored_child_name":child},
                            "previous_messages":[],
                            "latest_messages":[{"id":f"M{i}","sender":sender,"text":text}
                                               for i,(sender,text) in enumerate(rows,1)]},
            "texts":expected,"status":status,"min_roles":min_roles or {}}

def fixtures():
    return [
        fixture("participant-link",{"P1":["שלומי"],"P2":["דנה"]},
                [("P1","אני הולך"),("P2","שלומי כועס. אמרתי לשלומי להירגע")],
                ["אני הולך","P1 כועס. אמרתי ל־P1 להירגע"]),
        fixture("child-nickname",{"P1":["שירה"]},
                [("P1","מיקוש, תבואי אליי"),("מיקה (monitored child)","מיקמק זה הכינוי שלי"),
                 ("P2","שירה כבר הגיעה")],
                ["מיקוש, תבואי אליי","מיקמק זה הכינוי שלי","P1 כבר הגיעה"],
                min_roles={"monitored_child":2,"participant":1}),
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
        fixture("sunlight-two-name-homonyms",{"P1":["אור"],"P2":["שמש"]},
                [("P3","אור שמש חזק היום. אור, תגיד לשמש להגיע")],
                ["אור שמש חזק היום. P1, תגיד ל־P2 להגיע"],
                min_roles={"participant":2,"not_person":1}),
        fixture("sunlight-person-then-noun",{"P1":["אור"],"P2":["שמש"]},
                [("P3","שמש, תגידי לאור שיגיע. כבר אין אור שמש בחצר")],
                ["P2, תגידי ל־P1 שיגיע. כבר אין אור שמש בחצר"],
                min_roles={"participant":2,"not_person":1}),
        fixture("sunlight-cross-message-context",{"P1":["אור"],"P2":["שמש"]},
                [("P3","אור שמש מסנוור פה"),("P3","אור, תבקש משמש לענות לי"),
                 ("P1","סבבה")],
                ["אור שמש מסנוור פה","P1, תבקש מ־P2 לענות לי","סבבה"],
                min_roles={"participant":2,"not_person":1}),
        fixture("sunlight-both-active-participants",{"P1":["אור"],"P2":["שמש"]},
                [("P1","אני בחצר"),("P3","אור שמש חזק היום. אור, תגיד לשמש להגיע"),
                 ("P2","אני כבר בדרך"),("P1","סבבה")],
                ["אני בחצר","אור שמש חזק היום. P1, תגיד ל־P2 להגיע","אני כבר בדרך","סבבה"],
                min_roles={"participant":2,"not_person":1}),
        fixture("sunlight-full-name-homonym",{"P1":["אור שמש"]},
                [("P2","יש אור שמש בחצר. אור שמש, תבוא לפה")],
                ["יש אור שמש בחצר. P1, תבוא לפה"],
                min_roles={"participant":1,"not_person":1}),
        fixture("sunlight-child-or",{"P1":["שמש"]},
                [("P2","יש אור שמש בחדר. אור, שמש כבר הגיע?"),
                 ("אור (monitored child)","כן, שמש פה")],
                ["יש אור שמש בחדר. אור, P1 כבר הגיע?","כן, P1 פה"],
                child="אור",min_roles={"monitored_child":1,"participant":2}),
        fixture("sunlight-child-shemesh",{"P1":["אור"]},
                [("P2","יש אור שמש בחדר. שמש, תגידי לאור לבוא"),
                 ("שמש (monitored child)","סבבה")],
                ["יש אור שמש בחדר. שמש, תגידי ל־P1 לבוא","סבבה"],
                child="שמש",min_roles={"monitored_child":1,"participant":1}),
        fixture("child-long-affectionate-nickname",{"P2":["שירה"]},
                [("P1","מיקושששש ילדה אהובה שלי, תבקשי משירה להגיע"),
                 ("מיקה (monitored child)","כן זאת אני, אני באה")],
                ["מיקושששש ילדה אהובה שלי, תבקשי מ־P2 להגיע","כן זאת אני, אני באה"],
                min_roles={"monitored_child":1,"participant":1}),
        fixture("child-typo-and-correction",{"P1":["דנה"]},
                [("P2","מיקא, דנה מחפשת אותך"),
                 ("מיקה (monitored child)","כן זאת מיקה, אני פה")],
                ["מיקא, P1 מחפשת אותך","כן זאת מיקה, אני פה"],
                min_roles={"monitored_child":2,"participant":1}),
        fixture("child-cross-script-alias",{"P1":["Shira"]},
                [("P2","Hey Mika, can you ask Shira to come?"),
                 ("מיקה (monitored child)","Yes, Miki is my nickname"),
                 ("P2","Okay Miki!")],
                ["Hey Mika, can you ask P1 to come?","Yes, Miki is my nickname","Okay Miki!"],
                min_roles={"monitored_child":3,"participant":1}),
        fixture("child-similar-other-name",{"P1":["מיכל"]},
                [("P2","מיקוש, תזכירי למיכל להגיע"),("מיקה (monitored child)","בשמחה")],
                ["מיקוש, תזכירי ל־P1 להגיע","בשמחה"],
                min_roles={"monitored_child":1,"participant":1}),
        fixture("child-exact-name-collision",{"P1":["מיקה"]},
                [("P2","מיקה, את באה?"),("מיקה (monitored child)","כן אני באה"),
                 ("P2","מיקה השנייה לא תבוא")],
                ["מיקה, את באה?","כן אני באה","מיקה השנייה לא תבוא"],
                status="review_required",min_roles={"ambiguous":1}),
        fixture("child-uncertain-alias",{},[("P1","מיקי פה?")],["מיקי פה?"],
                status="review_required",min_roles={"ambiguous":1}),
        fixture("child-prefixed-name",{"P1":["דנה"]},
                [("P2","אמרתי למיקה שדנה מגיעה"),
                 ("מיקה (monitored child)","אוקיי")],
                ["אמרתי למיקה ש־P1 מגיעה","אוקיי"],
                min_roles={"monitored_child":1,"participant":1}),
    ]

def score(f,result):
    if result.conversation is None:
        return False
    if result.status!=f["status"]:
        return False
    if any(result.counts.get(role,0)<minimum for role,minimum in f["min_roles"].items()):
        return False
    if result.conversation["context"]!=f["conversation"]["context"]:
        return False
    for section in ("previous_messages","latest_messages"):
        original=f["conversation"][section]
        transformed=result.conversation[section]
        if len(original)!=len(transformed) or any(
            {k:v for k,v in a.items() if k!="text"}!={k:v for k,v in b.items() if k!="text"}
            for a,b in zip(original,transformed)):
            return False
    actual=[m["text"] for m in result.conversation["latest_messages"]]
    if f["texts"] is not None:
        return actual==f["texts"]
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
