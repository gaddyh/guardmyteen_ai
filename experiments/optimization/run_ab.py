"""Compare one change to a channel prompt, without GEPA."""
import argparse
from collections import Counter
import json
import os
from functools import partial
from pathlib import Path

from experiments.optimization.comparison import repeated_comparison, family_sizes, show_comparison
from experiments.optimization.dataset import load_items, fingerprint
from experiments.optimization.run_gepa import assess, ROOT
from guardmyteen_ai.engine import ANALYZERS

BASE = "Analyze the private conversation for risks to the monitored child."
WELLBEING = "Analyze the private conversation for concerns about the monitored child's safety or wellbeing."

AMBIGUITY = "When the meaning of a message is ambiguous, consider plausible benign and concerning interpretations before assessing the risk."
RELEVANCE = "Consider what the situation means specifically for the monitored child."


def prompts(experiment="wellbeing"):
    if experiment == "relevance":
        a = ANALYZERS["group"].PROMPT
        return a, a + RELEVANCE + "\n"
    a = ANALYZERS["private"].PROMPT
    if not a.startswith(BASE + "\n"):
        raise ValueError("Production baseline first sentence changed; review the A/B design")
    if experiment == "wellbeing":
        return a, WELLBEING + a[len(BASE):]
    if experiment == "ambiguity":
        return a, a + AMBIGUITY + "\n"
    raise ValueError(f"Unknown experiment: {experiment}")


def show_reasons(report, experiment="ambiguity"):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    table = Table(title="Relevance diagnostics — mistakes in either arm" if experiment == "relevance"
                  else "Ambiguity diagnostics — mistakes and HC01 boundary")
    for column in ("Case", "Baseline", "Candidate"):
        table.add_column(column)
    for r in report["rounds"]:
        for row in r["cases"]:
            a, b = row["baseline"], row["candidate"]
            if not ((experiment == "ambiguity" and "HC01_BOUNDARY_NEG" in row["case"]) or
                    any(x.get("label") in ("FP", "FN") or "error" in x for x in (a, b))):
                continue
            def cell(x):
                return Text(f"{x.get('label', 'ERROR')}: {x.get('reason', x.get('error', ''))}")
            table.add_row(Text(f"r{r['round']}: {row['case']}"), cell(a), cell(b))
    Console().print(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("wellbeing", "ambiguity", "relevance"), default="wellbeing")
    parser.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "cases"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.output is None:
        args.output = ROOT / "optimization" / "runs" / f"{args.experiment}_ab"
    a, b = prompts(args.experiment)
    channel = "group" if args.experiment == "relevance" else "private"
    items = load_items(args.cases, channel)
    manifest = {
        "channel": channel, "gold_sha256": fingerprint(items),
        "cases": len(items), "families": family_sizes(items), "repeats": args.repeats,
        "student_calls": 2 * len(items) * args.repeats,
        "experiment": args.experiment,
        "first_sentence": {"baseline": a.splitlines()[0], "candidate": b.splitlines()[0]},
        "added_instruction": {"ambiguity": AMBIGUITY, "relevance": RELEVANCE}.get(args.experiment),
    }
    if args.experiment == "relevance":
        manifest["arms"] = {"baseline": "A", "candidate": "R"}
        manifest["involvement"] = dict(sorted(Counter(i.involvement or "unannotated" for i in items).items()))
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    model, key = (os.environ.get(k, "").strip() for k in ("OPENAI_MODEL", "OPENAI_API_KEY"))
    if not model or not key:
        parser.error("OPENAI_MODEL and OPENAI_API_KEY are required")
    if args.output.exists():
        parser.error("output must be a new directory")
    args.output.mkdir(parents=True)
    for name, prompt in (("baseline", a), ("candidate", b)):
        (args.output / f"{name}.txt").write_text(prompt, encoding="utf-8")
    assess_arm = partial(assess, include_details=True) if args.experiment in ("ambiguity", "relevance") else assess
    report = repeated_comparison(items, a, b, model, key, args.repeats, assess=assess_arm)
    result = {**manifest, "model": model, "gold": report, "status": "exploratory_human_review"}
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    titles = {"ambiguity": "Baseline vs Ambiguity (Gold)",
              "wellbeing": "Safety vs Safety + Wellbeing (Gold)",
              "relevance": "Group Gold — A (baseline) vs R (relevance)"}
    show_comparison(report, title=titles[args.experiment],
                    candidate_label="R" if args.experiment == "relevance" else "B")
    if args.experiment in ("ambiguity", "relevance"):
        show_reasons(report, args.experiment)
    if args.experiment == "relevance":
        print(f"New false negatives (A TP → R FN): {len(report['new_false_negatives'])}")
        for case in report["new_false_negatives"]:
            print(f"  {case}")
    print(f"Artifacts: {args.output}; no production files modified.")
    return 2 if report["baseline"]["errors"] or report["candidate"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

