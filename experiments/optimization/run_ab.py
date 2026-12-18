"""Compare one change to the private prompt, without GEPA."""
import argparse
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


def prompts(experiment="wellbeing"):
    a = ANALYZERS["private"].PROMPT
    if not a.startswith(BASE + "\n"):
        raise ValueError("Production baseline first sentence changed; review the A/B design")
    if experiment == "wellbeing":
        return a, WELLBEING + a[len(BASE):]
    if experiment == "ambiguity":
        return a, a + AMBIGUITY + "\n"
    raise ValueError(f"Unknown experiment: {experiment}")


def show_reasons(report):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    table = Table(title="Ambiguity diagnostics — mistakes and HC01 boundary")
    for column in ("Case", "Baseline", "Candidate"):
        table.add_column(column)
    for r in report["rounds"]:
        for row in r["cases"]:
            a, b = row["baseline"], row["candidate"]
            if not ("HC01_BOUNDARY_NEG" in row["case"] or
                    any(x.get("label") in ("FP", "FN") or "error" in x for x in (a, b))):
                continue
            def cell(x):
                return Text(f"{x.get('label', 'ERROR')}: {x.get('reason', x.get('error', ''))}")
            table.add_row(Text(f"r{r['round']}: {row['case']}"), cell(a), cell(b))
    Console().print(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("wellbeing", "ambiguity"), default="wellbeing")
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
    items = load_items(args.cases, "private")
    manifest = {
        "channel": "private", "gold_sha256": fingerprint(items),
        "cases": len(items), "families": family_sizes(items), "repeats": args.repeats,
        "student_calls": 2 * len(items) * args.repeats,
        "experiment": args.experiment,
        "first_sentence": {"baseline": a.splitlines()[0], "candidate": b.splitlines()[0]},
        "added_instruction": AMBIGUITY if args.experiment == "ambiguity" else None,
    }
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
    report = repeated_comparison(items, a, b, model, key, args.repeats, assess=partial(assess, include_details=True) if args.experiment == "ambiguity" else assess)
    result = {**manifest, "model": model, "gold": report, "status": "exploratory_human_review"}
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    show_comparison(report, title=("Baseline vs Ambiguity (Gold)" if args.experiment == "ambiguity"
                                   else "Safety vs Safety + Wellbeing (Gold)"))
    if args.experiment == "ambiguity":
        show_reasons(report)
    print(f"Artifacts: {args.output}; no production files modified.")
    return 2 if report["baseline"]["errors"] or report["candidate"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
