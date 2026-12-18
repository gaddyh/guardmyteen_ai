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
from experiments.optimization.metric import score_decision, compare_results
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
             *, call=None, reflection_lm=None):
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
                          num_threads=threads, seed=seed, use_merge=False)
    with dspy.context(lm=lm, adapter=EngineAdapter(), disable_history=True):
        optimized = optimizer.compile(student, trainset=examples(train), valset=examples(val))
    if failures:
        raise RuntimeError(f"Optimization had operational failures; no candidate saved: {dict(failures)}")
    instructions = optimized.signature.instructions
    return prompt if instructions == prompt.strip() else instructions


def assess(items, prompt, model, api_key, *, call=None):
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
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reflection-model", default=os.getenv("OPENAI_REFLECTION_MODEL"))
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "candidate")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print split; zero model calls")
    args = parser.parse_args(argv)
    if args.budget < 1 or args.threads < 1:
        parser.error("budget and threads must be positive")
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
    candidate = optimize(train, val, prompt, model, reflection, key, args.budget, args.threads, args.seed)
    if not candidate.strip():
        raise RuntimeError("GEPA returned a blank candidate")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "candidate.txt").write_text(candidate, encoding="utf-8")
    (args.output / "baseline.txt").write_text(prompt, encoding="utf-8")
    print("Comparing baseline and candidate on all selected-channel Gold examples...")
    gold_report = compare_results(assess(gold, prompt, model, key), assess(gold, candidate, model, key))
    report = {**manifest, "model": model, "reflection_model": reflection, "gold": gold_report,
              "heldout": None, "status": "heldout_required"}
    if heldout:
        print("Evaluating independent held-out examples (not used for optimization)...")
        report["heldout"] = compare_results(assess(heldout, prompt, model, key),
                                             assess(heldout, candidate, model, key))
        report["heldout_sha256"] = fingerprint(heldout)
        report["status"] = ("human_review_required" if gold_report["passes_safety_gate"]
                            and gold_report["fp_improved"] and report["heldout"]["passes_safety_gate"]
                            else "candidate_rejected")
    elif not gold_report["passes_safety_gate"] or not gold_report["fp_improved"]:
        report["status"] = "candidate_rejected"
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Artifacts: {args.output}; no production files modified.")
    return 1 if report["status"] == "candidate_rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
