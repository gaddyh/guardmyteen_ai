"""Offline DSPy GEPA experiment. Never changes the production prompt.

Run from repository root: python -m experiments.optimization.run_gepa --dry-run
"""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import threading

import httpx

from experiments.optimization.dataset import load_items, split_families, check_heldout, fingerprint
from experiments.optimization.metric import score_decision
from experiments.optimization.comparison import (repeated_comparison, family_scores,
                                                  family_sizes, show_comparison)
from experiments.run import ContextSweepRequest
from guardmyteen_ai.engine import ANALYZERS, AnalysisEngine, model_input_json
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parents[1]


def decode_input(conversation):
    """Reverse only the sender rendering, to call exactly the normal engine."""
    raw = json.loads(conversation)
    marker = f"{raw['context']['monitored_child_name']} (monitored child)"
    for section in ("previous_messages", "latest_messages"):
        for msg in raw[section]:
            if msg["sender"] == marker:
                msg["sender"] = "monitored_child"
    request = ContextSweepRequest.model_validate({"request_id": "gepa", **raw})
    if model_input_json(request) != conversation:
        raise ValueError("Model-facing envelope changed during round trip")
    return request


async def engine_call(conversation, prompt, model, api_key):
    async with httpx.AsyncClient(timeout=60) as client:
        engine = AnalysisEngine(OpenAIProvider(client, api_key=api_key, model=model))
        result = await engine.analyze(decode_input(conversation), prompt=prompt)
        return result.decision.model_dump()


def optimize(train, val, prompt, model, reflection_model, api_key, budget, threads, seed,
             *, call=None, reflection_lm=None, diagnostics=None, selection="variant"):
    import dspy

    class DecisionSignature(dspy.Signature):
        conversation: str = dspy.InputField(desc="Exact model-facing conversation JSON")
        parent_should_know: bool = dspy.OutputField()
        reason: str = dspy.OutputField()
        evidence_message_ids: list[str] = dspy.OutputField()

    failures = Counter()
    lock = threading.Lock()

    def invoke(conversation, instructions):
        # DSPy normalizes trailing whitespace on signatures; keep the seed
        # prompt byte-for-byte identical to the existing production prompt.
        if instructions == prompt.strip():
            instructions = prompt
        if call is not None:
            return call(conversation, instructions)
        return asyncio.run(engine_call(conversation, instructions, model, api_key))

    class EngineAdapter(dspy.ChatAdapter):
        def __call__(self, lm, lm_kwargs, signature, demos, inputs):
            if set(signature.input_fields) != {"conversation"}:
                return super().__call__(lm, lm_kwargs, signature, demos, inputs)
            if demos:
                raise ValueError("This experiment optimizes only instructions, not demonstrations")
            try:
                return [invoke(inputs["conversation"], signature.instructions)]
            except Exception as exc:
                with lock:
                    failures[type(exc).__name__] += 1
                # DSPy can catch errors during evaluation. We refuse to return
                # an optimized artifact if *any* rollout failed.
                raise

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        actual = {key: getattr(pred, key) for key in
                  ("parent_should_know", "reason", "evidence_message_ids")}
        score, _, feedback = score_decision(gold.expected, actual)
        return dspy.Prediction(score=score, feedback=feedback)

    def examples(items):
        return [dspy.Example(conversation=i.conversation, expected=i.expected)
                .with_inputs("conversation") for i in items]

    student = dspy.Predict(DecisionSignature.with_instructions(prompt))
    # Student requests use EngineAdapter, not LiteLLM. Reflection alone uses
    # DSPy's LM client. Neither saves conversation histories nor uses its cache.
    lm = reflection_lm or dspy.LM(f"openai/{reflection_model}", model_type="responses",
                                 api_key=api_key, store=False, cache=False,
                                 temperature=1.0, max_tokens=16000, num_retries=0)
    optimizer = dspy.GEPA(metric=metric, reflection_lm=lm, max_metric_calls=budget,
                          num_threads=threads, seed=seed, use_merge=False, track_stats=True)
    with dspy.context(lm=lm, adapter=EngineAdapter(), disable_history=True):
        optimized = optimizer.compile(student, trainset=examples(train), valset=examples(val))
    if failures:
        raise RuntimeError(f"Optimization had operational failures; no candidate saved: {dict(failures)}")
    stats = optimized.detailed_results
    records = []
    for idx, (aggregate, subscores) in enumerate(zip(stats.val_aggregate_scores, stats.val_subscores)):
        # DSPy 3.1.2 annotates a list, but GEPA returns an index-to-score dict.
        # Require full validation coverage before comparing candidates.
        if isinstance(subscores, dict):
            if set(subscores) != set(range(len(val))):
                raise ValueError("Incomplete validation coverage; cannot compare families")
            subscores = [subscores[i] for i in range(len(val))]
        per_family, macro = family_scores(val, subscores)
        records.append({"index": idx, "parents": stats.parents[idx],
                        "validation_accuracy": aggregate, "family_macro_accuracy": macro,
                        "by_family": per_family,
                        "validation_FN": sum(float(score) == 0.0 and item.expected["parent_should_know"]
                                             for item, score in zip(val, subscores)),
                        "validation_FP": sum(float(score) == 0.0 and not item.expected["parent_should_know"]
                                             for item, score in zip(val, subscores)),
                        "scores_by_case": {item.key: score for item, score in zip(val, subscores)}})
    chosen = stats.best_idx
    if selection == "family":
        # Re-rank the already evaluated candidates; GEPA's internal search remains
        # the original decision score. Prefer fewer FNs, then original index on ties.
        chosen = max(range(len(records)), key=lambda i: (
            records[i]["family_macro_accuracy"], -records[i]["validation_FN"], -i))
    if diagnostics is not None:
        diagnostics.update({"evaluated_candidates_including_seed": len(records),
                            "metric_calls": stats.total_metric_calls,
                            "full_validation_evals": stats.num_full_val_evals,
                            "gepa_best_index": stats.best_idx, "selected_index": chosen,
                            "selection": selection, "candidates": records})
    instructions = (optimized if chosen == stats.best_idx else stats.candidates[chosen]).signature.instructions
    return prompt if instructions == prompt.strip() else instructions


def assess(items, prompt, model, api_key, *, call=None, include_details=False):
    rows = {}
    for item in items:
        try:
            actual = (call(item.conversation, prompt) if call is not None else
                      asyncio.run(engine_call(item.conversation, prompt, model, api_key)))
            score, evidence, _ = score_decision(item.expected, actual)
            rows[item.key] = {
                "label": ("T" if score else "F") + ("P" if actual["parent_should_know"] else "N"),
                "evidence_ok": evidence,
            }
            if include_details:
                rows[item.key].update(reason=actual["reason"], evidence_message_ids=actual["evidence_message_ids"])
        except ProviderError as exc:
            rows[item.key] = {"error": str(exc)}
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=tuple(ANALYZERS), default="private")
    parser.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "cases"])
    parser.add_argument("--heldout", type=Path, nargs="+",
                        help="Independent approved cases, never supplied to GEPA")
    parser.add_argument("--budget", type=int, default=150, help="GEPA metric-call budget (approximate)")
    parser.add_argument("--repeats", type=int, default=3, help="Full Gold/held-out repeats per arm")
    parser.add_argument("--selection", choices=("variant", "family"), default="variant",
                        help="Re-rank evaluated candidates by variant accuracy or equal-family macro")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reflection-model", default=os.getenv("OPENAI_REFLECTION_MODEL"))
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "candidate")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print split; zero model calls")
    args = parser.parse_args(argv)
    if args.budget < 1 or args.threads < 1 or args.repeats < 1:
        parser.error("budget, threads and repeats must be positive")
    gold = load_items(args.cases, args.channel)
    train, val = split_families(gold, args.seed)
    heldout = load_items(args.heldout, args.channel) if args.heldout else []
    if heldout:
        check_heldout(gold, heldout)
    manifest = {
        "channel": args.channel, "seed": args.seed, "budget": args.budget,
        "gold_sha256": fingerprint(gold),
        "train_families": sorted({i.family for i in train}),
        "validation_families": sorted({i.family for i in val}),
        "validation_family_sizes": family_sizes(val),
        "selection": args.selection, "repeats": args.repeats,
        "counts": {"gold": len(gold), "train": len(train), "validation": len(val), "heldout": len(heldout)},
    }
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    model = os.environ.get("OPENAI_MODEL", "").strip()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not model or not key:
        parser.error("OPENAI_MODEL and OPENAI_API_KEY are required")
    if args.budget <= len(val):
        parser.error("budget must exceed validation-set size")
    reflection = args.reflection_model or model
    if args.output.exists():
        parser.error("output must be a new directory (keep previous results immutable)")
    prompt = ANALYZERS[args.channel].PROMPT
    print(f"Optimizing {args.channel}; student={model}, reflection={reflection}")
    diagnostics = {}
    candidate = optimize(train, val, prompt, model, reflection, key, args.budget, args.threads, args.seed,
                         diagnostics=diagnostics, selection=args.selection)
    if not candidate.strip():
        raise RuntimeError("GEPA returned a blank candidate")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "candidate.txt").write_text(candidate, encoding="utf-8")
    (args.output / "baseline.txt").write_text(prompt, encoding="utf-8")
    report = {**manifest, "model": model, "reflection_model": reflection,
              "optimization": diagnostics, "gold": None, "heldout": None,
              "status": "no_change"}
    # Full case-level diagnostics are saved to report.json, without raw traces.
    print(json.dumps({**{k: v for k, v in diagnostics.items() if k != "candidates"},
                      "candidates": [{k: v for k, v in record.items() if k != "scores_by_case"}
                                     for record in diagnostics.get("candidates", [])]}, indent=2))
    if candidate != prompt:
        print("Comparing baseline and candidate on all selected-channel Gold examples...")
        gold_report = repeated_comparison(gold, prompt, candidate, model, key, args.repeats, assess=assess)
        report.update(gold=gold_report, status="heldout_required")
        show_comparison(gold_report, title="GEPA vs Baseline (Gold)")
        gold_pass = gold_report["passes_safety_gate"] and gold_report["fp_improved"]
        if not gold_pass:
            report["status"] = "candidate_rejected"
        # Do not spend held-out data on candidates already rejected by Gold.
        elif heldout:
            print("Evaluating independent held-out examples (not used for optimization)...")
            heldout_report = repeated_comparison(heldout, prompt, candidate, model, key,
                                                 args.repeats, assess=assess)
            report["heldout"] = heldout_report
            report["heldout_sha256"] = fingerprint(heldout)
            show_comparison(heldout_report, title="GEPA vs Baseline (Held-out)")
            report["status"] = ("human_review_required" if heldout_report["passes_safety_gate"]
                                else "candidate_rejected")
    else:
        print("NO_CHANGE: GEPA selected the original prompt. No comparison calls or held-out exposure.")
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "selected_index": diagnostics["selected_index"]}, indent=2))
    print(f"Artifacts: {args.output}; no production files modified.")
    return 1 if report["status"] == "candidate_rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
