"""Compare only the first sentence of the private prompt, without GEPA."""
import argparse
import json
import os
from pathlib import Path

from experiments.optimization.comparison import repeated_comparison, family_sizes, show_comparison
from experiments.optimization.dataset import load_items, fingerprint
from experiments.optimization.run_gepa import assess, ROOT
from guardmyteen_ai.engine import ANALYZERS

BASE = "Analyze the private conversation for risks to the monitored child."
WELLBEING = "Analyze the private conversation for concerns about the monitored child's safety or wellbeing."


def prompts():
    a = ANALYZERS["private"].PROMPT
    if not a.startswith(BASE + "\n"):
        raise ValueError("Production baseline first sentence changed; review the A/B design")
    return a, WELLBEING + a[len(BASE):]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "cases"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "wellbeing_ab")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats must be positive")
    a, b = prompts()
    items = load_items(args.cases, "private")
    manifest = {
        "channel": "private", "gold_sha256": fingerprint(items),
        "cases": len(items), "families": family_sizes(items), "repeats": args.repeats,
        "student_calls": 2 * len(items) * args.repeats,
        "first_sentence": {"baseline": BASE, "candidate": WELLBEING},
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
    report = repeated_comparison(items, a, b, model, key, args.repeats, assess=assess)
    result = {**manifest, "model": model, "gold": report, "status": "exploratory_human_review"}
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    show_comparison(report, title="Safety vs Safety + Wellbeing (Gold)")
    print(f"Artifacts: {args.output}; no production files modified.")
    return 2 if report["baseline"]["errors"] or report["candidate"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
