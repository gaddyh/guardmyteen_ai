"""Compare native Echo Security to frozen GuardMyTeen C on private Gold or held-out."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from experiments.optimization.comparison import family_sizes
from experiments.optimization.dataset import check_heldout, fingerprint, load_items
from experiments.optimization.metric import score_decision
from experiments.optimization.run_abc import evaluate, show, three_prompts
from experiments.optimization.run_gepa import ROOT, assess
from experiments.optimization.run_heldout import DEFAULT_CASES, load_review_items

BRIDGE = Path(__file__).with_name("echo_security_bridge.py").resolve()


def echo_request(repo, python, request):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "src")
    for key in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        env.pop(key, None)
    env.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", LANGCHAIN_TRACING="false")
    try:
        proc = subprocess.run([str(python), str(BRIDGE)], cwd=repo, env=env,
                              input=json.dumps(request, ensure_ascii=False), text=True,
                              capture_output=True, check=True,
                              timeout=90 + 150 * len(request.get("items", [])))
        return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"Echo bridge failed ({type(exc).__name__}); check Echo checkout and venv") from None


def echo_rows(items, model, *, invoke):
    # Ground truth stays in the comparison process, never sent to Echo.
    response = invoke({"action": "analyze", "model": model,
                       "items": [{"case_id": i.case_id, "key": i.key,
                                  "conversation": json.loads(i.conversation)} for i in items]})
    if set(response) != {i.key for i in items}:
        raise ValueError("Echo response does not match the requested cases")
    rows = {}
    for item in items:
        actual = response[item.key]
        if "error" in actual:
            rows[item.key] = {"error": actual["error"]}
            continue
        if type(actual["parent_should_know"]) is not bool:
            rows[item.key] = {"error": "Echo returned an operational null"}
            continue
        score, evidence, _ = score_decision(item.expected, actual)
        rows[item.key] = {**actual, "label": ("T" if score else "F") +
                          ("P" if actual["parent_should_know"] else "N"), "evidence_ok": evidence}
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--echo-repo", type=Path, default=ROOT.parent.parent / "echo-v2")
    parser.add_argument("--echo-python", type=Path, help="Echo interpreter; default <echo-repo>/.venv/bin/python")
    parser.add_argument("--dataset", choices=("heldout", "gold"), default="heldout")
    parser.add_argument("--cases", type=Path, help="Override held-out directory (heldout mode only)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.dataset == "gold" and args.cases is not None:
        parser.error("--cases is only allowed with --dataset heldout; Gold mode evaluates all private Gold")
    if args.output is None:
        args.output = ROOT / "optimization" / "runs" / f"{args.dataset}_echo_c"
    repo = args.echo_repo.resolve()
    python = (args.echo_python or repo / ".venv" / "bin" / "python").absolute()
    if not repo.is_dir() or not python.is_file():
        parser.error("Echo checkout/interpreter missing; set --echo-repo and --echo-python")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=repo, text=True).strip()
        if dirty:
            parser.error("Echo tracked files are modified; use a clean checkout")
        meta = echo_request(repo, python, {"action": "probe"})
        gold = load_items([ROOT / "cases"], "private")
        if args.dataset == "gold":
            items = gold
        else:
            items = load_review_items(args.cases or DEFAULT_CASES)
            check_heldout(gold, items)
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        parser.error(str(exc))
    model, key = (os.environ.get(k, "").strip() for k in ("OPENAI_MODEL", "OPENAI_API_KEY"))
    instructions = {"E": meta["prompt"], "C": three_prompts()["C"]}
    manifest = {"channel": "private", "dataset": args.dataset,
                "gold_sha256": fingerprint(gold),
                "label_status": "approved_expected", "cases": len(items), "families": family_sizes(items),
                "positives": sum(i.expected["parent_should_know"] for i in items),
                "repeats": args.repeats, "student_calls": len(items)*2*args.repeats,
                "model": model or None, "echo_commit": revision,
                "echo_security": {k: v for k, v in meta.items() if k != "prompt"},
                "comparison": "native analyzers; same messages; different native input/output contracts",
                "echo_window": "all supplied messages including previous days; native scheduler not invoked"}
    if args.dataset == "heldout":
        manifest["heldout_sha256"] = fingerprint(items)
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    if not model or not key:
        parser.error("OPENAI_MODEL and OPENAI_API_KEY are required")
    if args.output.exists():
        parser.error("output must be a new directory")
    args.output.mkdir(parents=True)
    for arm, prompt in instructions.items():
        (args.output / f"{arm}.txt").write_text(prompt, encoding="utf-8")

    def dispatch(items, prompt, model, key, *, include_details):
        if prompt == instructions["E"]:
            try:
                return echo_rows(items, model, invoke=lambda request: echo_request(repo, python, request))
            except (RuntimeError, ValueError) as exc:
                return {i.key: {"error": str(exc)} for i in items}
        return assess(items, prompt, model, key, include_details=include_details)

    report = evaluate(items, instructions, model, key, args.repeats, assess=dispatch)
    (args.output / "report.json").write_text(json.dumps(
        {**manifest, args.dataset: report, "status": "human_review_required"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    show(report, dataset_label="Held-out" if args.dataset == "heldout" else "Gold",
         show_all_reasons=args.dataset == "heldout")
    print(f"Artifacts: {args.output}; no production changes. Echo retries may add provider calls.")
    return 2 if any(row["errors"] for row in report["summary"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
