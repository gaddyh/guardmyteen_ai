"""Compare baseline, risk interpretations and meaning-first on private Gold."""
import argparse
import json
import os
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text

from experiments.optimization.comparison import accuracy, family_sizes
from experiments.optimization.dataset import load_items, fingerprint
from experiments.optimization.metric import compare_results
from experiments.optimization.run_ab import prompts, AMBIGUITY
from experiments.optimization.run_gepa import assess, ROOT

MEANING_FIRST = ("Before assessing risk, consider whether ambiguous words or messages "
                 "may have different meanings, including ordinary everyday interpretations.")
ARMS = ("A", "B", "C")


def three_prompts():
    a, b = prompts("ambiguity")
    return {"A": a, "B": b, "C": a + MEANING_FIRST + "\n"}


def evaluate(items, instructions, model, key, repeats, *, assess):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rounds = []
    totals = {arm: {} for arm in ARMS}
    families = {f"r{r}: {i.key}": i.family for r in range(1, repeats + 1) for i in items}
    for r in range(1, repeats + 1):
        offset = (r - 1) % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        outcomes = {}
        for arm in order:
            print(f"Round {r}/{repeats}: {arm} ({len(items)} calls)", flush=True)
            outcomes[arm] = assess(items, instructions[arm], model, key, include_details=True)
            if set(outcomes[arm]) != {i.key for i in items}:
                raise ValueError("Evaluation must return exactly the requested cases")
            totals[arm].update({f"r{r}: {k}": v for k, v in outcomes[arm].items()})
        rounds.append({"round": r, "order": order, "outcomes": outcomes})

    def counts(rows):
        return compare_results(rows, rows)["baseline"]

    by_family = {
        family: {arm: counts({k: v for k, v in totals[arm].items() if families[k] == family})
                 for arm in ARMS}
        for family in sorted({i.family for i in items})
    }
    summary = {arm: counts(totals[arm]) for arm in ARMS}
    macro = {arm: sum(accuracy(f[arm]) for f in by_family.values()) / len(by_family)
             for arm in ARMS}
    pairs = {}
    for left, right in (("A", "B"), ("A", "C"), ("B", "C")):
        comparison = compare_results(totals[left], totals[right])
        pairs[f"{left}->{right}"] = {
            "new_false_negatives": comparison["new_false_negatives"],
            "fp_improved": comparison["fp_improved"],
            "passes_safety_gate": comparison["passes_safety_gate"] and macro[right] >= macro[left],
        }
    return {"summary": summary, "family_macro_accuracy": macro, "by_family": by_family,
            "rounds": rounds, "paired_comparisons": pairs}


def show(report):
    console = Console()
    table = Table(title="A/B/C — Private Gold")
    for col in ("Arm", "TP", "FN", "FP", "TN", "Errors", "Evidence", "Accuracy", "Family macro"):
        table.add_column(col)
    labels = {"A": "A — Baseline", "B": "B — Risk interpretations", "C": "C — Meaning first"}
    for arm in ARMS:
        c = report["summary"][arm]
        table.add_row(labels[arm], *(str(c[k]) for k in ("TP", "FN", "FP", "TN", "errors", "evidence_pass")),
                      f"{accuracy(c):.1%}", f"{report['family_macro_accuracy'][arm]:.1%}")
    console.print(table)

    def fmt(c):
        return "/".join(str(c[k]) for k in ("TP", "FN", "FP", "TN", "errors"))

    table = Table(title="Decision by family (TP/FN/FP/TN/Errors)")
    for col in ("Family", *ARMS):
        table.add_column(col)
    for family, rows in report["by_family"].items():
        table.add_row(family, *(fmt(rows[arm]) for arm in ARMS))
    console.print(table)
    table = Table(title="Each repetition (TP/FN/FP/TN/Errors)")
    for col in ("Round", "Order", *ARMS):
        table.add_column(col)
    for r in report["rounds"]:
        stats = {arm: compare_results(r["outcomes"][arm], r["outcomes"][arm])["baseline"] for arm in ARMS}
        table.add_row(str(r["round"]), " ".join(r["order"]), *(fmt(stats[arm]) for arm in ARMS))
    console.print(table)

    table = Table(title="Paired comparison (exploratory, not deployment approval)")
    for col in ("Change", "FP improved", "New FN", "Safety gate"):
        table.add_column(col)
    for pair, details in report["paired_comparisons"].items():
        table.add_row(pair, str(details["fp_improved"]), str(len(details["new_false_negatives"])),
                      str(details["passes_safety_gate"]))
    console.print(table)

    table = Table(title="Reasons — mistakes and HC01 boundary")
    for col in ("Case", *ARMS):
        table.add_column(col)
    for r in report["rounds"]:
        for case in sorted(r["outcomes"]["A"]):
            rows = [r["outcomes"][arm][case] for arm in ARMS]
            if not ("HC01_BOUNDARY_NEG" in case or
                    any(x.get("label") in ("FP", "FN") or "error" in x for x in rows)):
                continue
            table.add_row(Text(f"r{r['round']}: {case}"), *(
                Text(f"{x.get('label', 'ERROR')}: {x.get('reason', x.get('error', ''))}") for x in rows))
    console.print(table)
    console.print("Correlated variants and repeated calls: not a production accuracy estimate.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "cases"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "ambiguity_abc")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats must be positive")
    items = load_items(args.cases, "private")
    instructions = three_prompts()
    manifest = {"channel": "private", "gold_sha256": fingerprint(items),
                "cases": len(items), "families": family_sizes(items), "repeats": args.repeats,
                "student_calls": len(ARMS) * len(items) * args.repeats,
                "added_instruction": {"A": None, "B": AMBIGUITY, "C": MEANING_FIRST}}
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    model, key = (os.environ.get(k, "").strip() for k in ("OPENAI_MODEL", "OPENAI_API_KEY"))
    if not model or not key:
        parser.error("OPENAI_MODEL and OPENAI_API_KEY are required")
    if args.output.exists():
        parser.error("output must be a new directory")
    args.output.mkdir(parents=True)
    for arm, prompt in instructions.items():
        (args.output / f"{arm}.txt").write_text(prompt, encoding="utf-8")
    report = evaluate(items, instructions, model, key, args.repeats, assess=assess)
    (args.output / "report.json").write_text(json.dumps(
        {**manifest, "model": model, "gold": report, "status": "exploratory_human_review"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    show(report)
    print(f"Artifacts: {args.output}; no production files modified.")
    return 2 if any(row["errors"] for row in report["summary"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
