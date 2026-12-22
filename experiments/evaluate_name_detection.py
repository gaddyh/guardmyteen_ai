"""Synthetic, hand-labelled mention detection challenges (not cognitive Gold)."""
import argparse
import asyncio
import json
import os

from guardmyteen_ai.pseudonymization import DetectionPlan, detect_names, apply_plan


def case(case_id, child, messages, expected):
    conversation = {"context": {"monitored_child_name": child, "chat_type": "group",
                                 "chat_name": "Synthetic group"},
                    "previous_messages": [],
                    "latest_messages": [{"id": f"M{i}", "sender": sender, "text": text}
                                        for i,(sender,text) in enumerate(messages,1)]}
    return {"case_id": case_id, "conversation": conversation,
            "expected": DetectionPlan(mentions=expected)}


def m(mid, surface, role, entity=None, occurrence=1):
    return dict(message_id=mid, surface=surface, occurrence=occurrence,
                role=role, entity_id=entity)


def fixtures():
    # Fictional conversations, labels are test assertions, not policy Gold.
    return [
        case("child-nicknames", "מיקה", [
            ("P1","מיקוש, את באה?"),("מיקה (monitored child)","כן אני באה"),
            ("P2","מיקמק, תגידי לשירה שגם תבוא")],
            [m("M1","מיקוש","monitored_child"),m("M3","מיקמק","monitored_child"),
             m("M3","שירה","other_person","E1")]),
        case("word-boundaries","מיקה",[("P1","יש סדנה מחר. דנה תגיע?"),
             ("P2","כן, אמרתי לדנה להגיע")],
             [m("M1","דנה","other_person","E1"),m("M2","דנה","other_person","E1")]),
        case("homonym","מיקה",[("P1","אור השמש חזק. אור, תביא כובע"),
             ("P2","אור כבר הביא")],
             [m("M1","אור","other_person","E1",2),m("M2","אור","other_person","E1")]),
        case("unknown-child-alias","מיקה",[("P1","מיקי מגיע?")],
             [m("M1","מיקי","ambiguous")]),
        case("exact-name-collision","מיקה",[("P1","יש עוד מיקה בכיתה, לא את"),
             ("מיקה (monitored child)","כן מכירה")],
             [m("M1","מיקה","ambiguous")]),
        case("explicit-alias","Noa",[("P1","Shira is my sister. We call her Shirush."),
             ("P2","Tell Shirush to call Shira's phone")],
             [m("M1","Shira","other_person","E1"),m("M1","Shirush","other_person","E1"),
              m("M2","Shirush","other_person","E1"),m("M2","Shira","other_person","E1")]),
        case("no-names","מיקה",[("P1","מה קורה?"),("מיקה (monitored child)","הכל טוב")],[]),
    ]


def key(mention):
    return mention.message_id, mention.surface, mention.occurrence


def score(expected, actual):
    exp = {key(m): m for m in expected.mentions}
    act = {key(m): m for m in actual.mentions}
    if len(act) != len(actual.mentions):
        raise ValueError("Duplicate detected mentions")
    both = set(exp)&set(act)
    common_other = [k for k in both if exp[k].role==act[k].role=="other_person"]
    pairs = [(a,b) for i,a in enumerate(common_other) for b in common_other[i+1:]]
    return {"expected_mentions":len(exp), "detected_mentions":len(act),
            "matched_mentions":len(both),
            "correct_roles":sum(exp[k].role==act[k].role for k in both),
            "missed_other_names":sum(m.role=="other_person" and
                (k not in act or act[k].role!="other_person") for k,m in exp.items()),
            "wrong_replacements":sum(m.role=="other_person" and
                (k not in exp or exp[k].role!="other_person") for k,m in act.items()),
            "child_wrong_replacements":sum(exp[k].role=="monitored_child" and
                act[k].role=="other_person" for k in both),
            "identity_pair_errors":sum((exp[a].entity_id==exp[b].entity_id)!=
                (act[a].entity_id==act[b].entity_id) for a,b in pairs)}


async def run(provider, model):
    totals = {}
    errors = 0
    failed_expected_mentions = 0
    for fixture in fixtures():
        actual = None
        try:
            completion = await detect_names(provider,fixture["conversation"],model=model)
            actual = completion.decision
            apply_plan(fixture["conversation"],actual,key=b"synthetic-tests-only",scope=fixture["case_id"])
            result = score(fixture["expected"],actual)
            for field, value in result.items():
                totals[field] = totals.get(field,0)+value
            print(fixture["case_id"],result)
            if result["matched_mentions"] != result["expected_mentions"] or result["correct_roles"] != result["expected_mentions"] or result["wrong_replacements"] or result["identity_pair_errors"]:
                # These are deliberately fictional, hand-authored fixtures only.
                print("  expected:", fixture["expected"].model_dump_json())
                print("  detected:", actual.model_dump_json())
        except Exception as exc:
            errors += 1
            failed_expected_mentions += len(fixture["expected"].mentions)
            print(fixture["case_id"],"error",type(exc).__name__)
            if actual is not None:
                # Show only local validation failures and the synthetic model plan.
                print("  local validation:", str(exc))
                print("  detected:", actual.model_dump_json())
    print(json.dumps({"totals_successful_cases":totals,"errors":errors,
                      "failed_expected_mentions":failed_expected_mentions,
                      "expected_mentions_all_cases":sum(len(f["expected"].mentions) for f in fixtures())},indent=2))
    return 2 if errors or any(totals.get(k) for k in
               ("missed_other_names","wrong_replacements","child_wrong_replacements","identity_pair_errors")) else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.dry_run:
        for fixture in fixtures():
            apply_plan(fixture["conversation"],fixture["expected"],key=b"synthetic-tests-only",scope=fixture["case_id"])
        print(f"{len(fixtures())} synthetic detection fixtures validated; no model calls")
        return 0
    import httpx
    from guardmyteen_ai.providers.openai import OpenAIProvider
    model=os.getenv("PSEUDONYMIZATION_MODEL")
    api_key=os.getenv("OPENAI_API_KEY")
    if not model or not api_key:
        parser.error("Set PSEUDONYMIZATION_MODEL and OPENAI_API_KEY locally")
    async def live():
        async with httpx.AsyncClient(timeout=90) as client:
            return await run(OpenAIProvider(client,api_key=api_key,model=model),model)
    return asyncio.run(live())


if __name__=="__main__":
    raise SystemExit(main())
