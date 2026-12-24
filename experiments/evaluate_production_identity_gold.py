"""Run the privacy-scrubbed, production-derived identity holdout against v3."""
import argparse
import asyncio
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

DEFAULT = Path("datasets/private/production_identity_gold_v3.json")


def load_dataset(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["version"] in ("production-identity-gold-v1", "production-identity-gold-v2", "production-identity-gold-v3")
    cases = data["cases"]
    assert data["source"]["case_count"] == len(cases)
    assert len({f["case_id"] for f in cases}) == len(cases)
    assert dict(Counter(f["category"] for f in cases)) == data["source"]["counts"]
    assert len({f["source_cluster"] for f in cases}) == data["source"]["source_cluster_count"]
    for f in cases:
        rows = f["conversation"]["latest_messages"]
        assert len(rows) == len(f["texts"]) >= 1
        assert rows[0]["text"] and f["texts"][0]
        assert f["conversation"]["context"]["chat_type"] == "group"
        assert f["conversation"]["previous_messages"] == []
        assert f["status"] in ("ready", "review_required")
        if "reference_mentions" in f:
            assert isinstance(f["reference_mentions"], list)
            continue
        if f["category"] in ("not_person", "monitored_child"):
            assert rows[0]["text"] == f["texts"][0]
        else:
            assert f["texts"][0].count("P1") == 1
            assert "P1" in f["roster"]
    pairs = defaultdict(list)
    for f in cases:
        if "pair_id" in f:
            pairs[f["pair_id"]].append(f)
    assert len(pairs) == data["source"].get("contrast_pair_count", 0)
    for pair in pairs.values():
        assert len(pair) == 2 and {f["contrast_side"] for f in pair} == {"person", "nonperson"}
        assert pair[0]["roster"] == pair[1]["roster"]
        assert pair[0]["conversation"]["context"] == pair[1]["conversation"]["context"]
    return data


def pair_summary(rows):
    pairs = defaultdict(list)
    for row in rows:
        if row.get("pair_id"):
            pairs[(row["rep"], row["pair_id"])].append(row)
    return {
        "pairs": len(pairs),
        "both_passed": sum(len(pair) == 2 and all(r["passed"] for r in pair) for pair in pairs.values()),
    }


def check_reference_plans(data):
    """Test the deterministic transformer with manually implied target plans."""
    import re
    from guardmyteen_ai.identity_pseudonymizer import (
        ChatIdentityRegistry, IdentityMention, IdentityPlan, apply_identity_plan,
    )
    from guardmyteen_ai.pseudonymization import _boundary
    totals = Counter()
    for f in data["cases"]:
        text = f["conversation"]["latest_messages"][0]["text"]
        category = f["category"]
        if "reference_mentions" in f:
            mentions = [IdentityMention(**m) for m in f["reference_mentions"]]
        elif category == "monitored_child":
            alias = f["conversation"]["context"]["monitored_child_name"]
            role, entity = "monitored_child", None
        else:
            alias = f["roster"]["P1"][0]
            role = "not_person" if category == "not_person" else "participant"
            entity = None if role == "not_person" else "P1"
        if "reference_mentions" not in f:
            if category == "participant_elongation":
                alias = re.search(re.escape(alias) + r"י+", text).group(0)
            matches = [m for m in re.finditer(re.escape(alias), text) if _boundary(text, *m.span())]
            mentions = [
                IdentityMention(message_id="M1", surface=alias, occurrence=i,
                                role=role, entity_id=entity, evidence_message_id=None)
                for i in range(1, len(matches) + 1)
            ]
        try:
            app = apply_identity_plan(
                f["conversation"], IdentityPlan(mentions=mentions),
                roster=f["roster"], registry=ChatIdentityRegistry(
                    key=b"reference-test-production-gold", scope=f["case_id"]))
            out, counts = app.conversation, app.counts
            # Partial pseudonymization: name uncertainty (refusals,
            # unresolved positions, preserved ambiguity) is a ready
            # PARTIAL outcome, never a review block.
            status = "ready"
            passed = ([m["text"] for m in out["latest_messages"]] == f["texts"]
                      and status == f["status"]
                      and all(counts.get(k,0)>=v for k,v in f["min_roles"].items())
                      and all(counts.get(k,0)<=v for k,v in f.get("max_roles",{}).items()))
            totals["passed" if passed else "mismatch"] += 1
            if not passed:
                print(f["case_id"], category, "reference mismatch")
        except Exception as exc:
            totals["rejected"] += 1
            print(f["case_id"], category, str(exc))
    print(json.dumps(dict(totals), indent=2))
    return 2 if totals["mismatch"] or totals["rejected"] else 0


async def evaluate(data, model, key, concurrency, repeat, output):
    import httpx
    from guardmyteen_ai.identity_pseudonymizer import ChatIdentityRegistry, IdentityPseudonymizer
    from guardmyteen_ai.providers.openai import OpenAIProvider
    from experiments.evaluate_identity_detection import score

    cases = data["cases"]
    sem = asyncio.Semaphore(concurrency)
    rows = []
    totals = defaultdict(Counter)
    async with httpx.AsyncClient(timeout=90) as client:
        provider = OpenAIProvider(client, api_key=key, model=model)
        async def evaluate_case(rep, f):
            async with sem:
                try:
                    detector = IdentityPseudonymizer(provider, model=model)
                    registry = ChatIdentityRegistry(
                        key=b"production-derived-holdout-evaluation-only",
                        scope=f'{f["case_id"]}-rep{rep}',
                    )
                    result = await detector.pseudonymize(
                        f["conversation"], roster=f["roster"], registry=registry,
                        include_plan=True,
                    )
                    passed = score(f, result) and all(result.counts.get(k, 0) <= v
                                                        for k, v in f.get("max_roles", {}).items())
                    actual = ([m["text"] for m in result.conversation["latest_messages"]]
                              if result.conversation else None)
                    record = {
                        "case_id": f["case_id"], "category": f["category"],
                        "source_cluster": f["source_cluster"], "rep": rep,
                        "passed": passed, "status": result.status, "counts": result.counts,
                        "calls": result.calls, "actual": actual, "expected": f["texts"],
                        "coverage_candidates": len(result.coverage_candidates),
                    }
                except Exception as exc:
                    record = {"case_id": f["case_id"], "category": f["category"],
                              "source_cluster": f["source_cluster"], "rep": rep,
                              "passed": False, "status": "error",
                              "error_type": type(exc).__name__}
                    passed = False
                if "pair_id" in f:
                    record["pair_id"] = f["pair_id"]
                    record["contrast_side"] = f["contrast_side"]
                outcome = "passed" if passed else "failed"
                for group in ("all", f["category"], f.get("source_kind", "production-derived")):
                    totals[group][outcome] += 1
                    totals[group]["calls_reported"] += record.get("calls", 0)
                    totals[group]["coverage_candidates"] += record.get("coverage_candidates", 0)
                rows.append(record)
                # The input is scrubbed; report only exact differences for failures.
                print(f'{len(rows)}/{len(cases)*repeat} {f["case_id"]} {f["category"]} '
                      f'{"PASS" if passed else "FAIL"} {record["status"]}', flush=True)
                if not passed:
                    print(json.dumps(record, ensure_ascii=False), flush=True)
        await asyncio.gather(*(evaluate_case(rep, f) for rep in range(1, repeat+1) for f in cases))
    summary = {k: dict(v) for k, v in totals.items()}
    if any(f.get("pair_id") for f in cases):
        summary["contrast_pairs"] = pair_summary(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps({
            "dataset_version": data["version"], "model": model, "repeat": repeat,
            "summary": summary, "rows": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 2 if totals["all"]["failed"] else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reference-check", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.concurrency < 1 or args.repeat < 1:
        p.error("concurrency and repeat must be >= 1")
    data = load_dataset(args.dataset)
    print(json.dumps({"case_count": len(data["cases"]), "categories": data["source"]["counts"],
                      "source_clusters": data["source"]["source_cluster_count"],
                      "source_counts": data["source"].get("source_counts", {})},
                     ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return 0
    if args.reference_check:
        return check_reference_plans(data)
    model, key = os.getenv("PSEUDONYMIZATION_MODEL"), os.getenv("OPENAI_API_KEY")
    if not model or not key:
        p.error("Set PSEUDONYMIZATION_MODEL and OPENAI_API_KEY locally")
    return asyncio.run(evaluate(data, model, key, args.concurrency, args.repeat, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
