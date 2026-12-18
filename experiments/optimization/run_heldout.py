"""Compare the frozen A and C prompts on independent private held-out cases."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.optimization.comparison import family_sizes
from experiments.optimization.dataset import check_heldout, fingerprint, load_items
from experiments.optimization.run_abc import evaluate, show, three_prompts
from experiments.optimization.run_gepa import ROOT, assess

DEFAULT_CASES = ROOT / "heldout" / "private"


def load_review_items(directory, *, provisional=False):
    """Use proposed labels only by explicit opt-in; never mutate source files."""
    if not directory.is_dir():
        raise ValueError(f"Held-out directory not found: {directory}")
    if not provisional:
        return load_items([directory], "private")
    with TemporaryDirectory() as tmp:
        paths = sorted(directory.rglob("*.json"))
        if not paths:
            raise ValueError("No held-out JSON cases found")
        for i, path in enumerate(paths):
            case = json.loads(path.read_text(encoding="utf-8"))
            if case["request"]["context"]["chat_type"] != "private":
                continue
            if case.get("expected") is None:
                case["expected"] = case.get("proposed_expected")
            (Path(tmp) / f"{i}.json").write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
        return load_items([Path(tmp)], "private")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "heldout_ac")
    parser.add_argument("--provisional-labels", action="store_true",
                        help="Explicitly score proposed labels for review only, not a release gate")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats must be positive")
    gold = load_items([ROOT / "cases"], "private")
    try:
        items = load_review_items(args.cases, provisional=args.provisional_labels)
        check_heldout(gold, items)
    except ValueError as exc:
        parser.error(str(exc))
    full = three_prompts()
    instructions = {arm: full[arm] for arm in ("A", "C")}
    manifest = {"channel": "private", "dataset": "heldout",
                "gold_sha256": fingerprint(gold), "heldout_sha256": fingerprint(items),
                "label_status": "provisional" if args.provisional_labels else "approved_expected",
                "cases": len(items), "families": family_sizes(items),
                "positives": sum(i.expected["parent_should_know"] for i in items),
                "negatives": sum(not i.expected["parent_should_know"] for i in items),
                "repeats": args.repeats, "student_calls": len(items) * 2 * args.repeats}
    print(json.dumps(manifest, indent=2))
    if args.provisional_labels:
        print("PROVISIONAL LABELS — not human-approved ground truth or a release gate.")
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
    # Proposed labels cannot approve any production change.
    if args.provisional_labels:
        for pair in report["paired_comparisons"].values():
            pair["passes_safety_gate"] = False
    (args.output / "report.json").write_text(json.dumps(
        {**manifest, "model": model, "heldout": report,
         "status": "provisional_review" if args.provisional_labels else "human_review_required"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    show(report, dataset_label="Held-out (provisional)" if args.provisional_labels else "Held-out",
         show_all_reasons=True)
    print(f"Artifacts: {args.output}; no Gold evaluations or production changes.")
    return 2 if any(row["errors"] for row in report["summary"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
