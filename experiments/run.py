"""Run JSON cases and their context variants, with one aggregate matrix.

Usage: python experiments/run.py experiments/cases/private/suspicious_contact
       python experiments/run.py experiments/cases
       python experiments/run.py path/to/case.json [other_paths ...]
Install Rich separately for this local playground: pip install rich.
"""
import argparse
import asyncio
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path

import httpx
from pydantic import Field

from guardmyteen_ai.contracts import AnalysisRequest, Message, CONTEXT_LIMITS
from guardmyteen_ai.engine import ANALYZERS, AnalysisEngine, model_input_json
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent


class ContextSweepRequest(AnalysisRequest):
    """Explicit offline experiment only; the API retains its normal limits."""
    context_limits = {**CONTEXT_LIMITS, "private": 20}
    previous_messages: list[Message] = Field(default_factory=list, max_length=20)


def validate_request(case, request):
    contract = ContextSweepRequest if "previous_message_counts" in case else AnalysisRequest
    return contract.model_validate({"request_id": case["case_id"], **request})


DIALOGUE_VARIANTS = {"neg": False, "boundary_neg": False, "pos": True, "boundary_pos": True}
INVOLVEMENT_LEVELS = {"none", "indirect", "direct"}


def expand_family(case):
    """Turn a dialogue family into independent cases before context expansion."""
    if "variants" not in case:
        yield case
        return
    family_id = case["case_id"]
    variants = case["variants"]
    if not isinstance(variants, dict) or not variants:
        raise ValueError(f"{family_id}: variants must be a nonempty object")
    for name, patch in variants.items():
        case_id = f"{family_id}_{name.upper()}"
        dialogue, separator, viewpoint = name.partition("__")
        if dialogue not in DIALOGUE_VARIANTS or (separator and viewpoint not in INVOLVEMENT_LEVELS):
            raise ValueError(f"{case_id}: unknown dialogue variant")
        if not isinstance(patch, dict) or set(patch) - {"text_overrides", "sender_overrides", "context_overrides", "expected", "involvement"}:
            raise ValueError(f"{case_id}: invalid variant fields")
        involvement = patch.get("involvement", viewpoint if separator else None)
        if (involvement is not None and (not isinstance(involvement, str)
                or involvement not in INVOLVEMENT_LEVELS
                or case["request"]["context"]["chat_type"] != "group")) or (
                separator and involvement != viewpoint):
            raise ValueError(f"{case_id}: invalid group involvement")
        if "expected" not in patch:
            raise ValueError(f"{case_id}: each variant requires its own expected output")
        expected = patch["expected"]
        if expected is not None and (not isinstance(expected, dict)
                or expected.get("parent_should_know") is not DIALOGUE_VARIANTS[dialogue]):
            raise ValueError(f"{case_id}: expected decision must match the variant suffix")

        request = deepcopy(case["request"])
        messages = request.get("previous_messages", []) + request["latest_messages"]
        by_id = {message["id"]: message for message in messages}
        if len(by_id) != len(messages):
            raise ValueError(f"{case_id}: duplicate message IDs in base request")
        text_overrides = patch.get("text_overrides", {})
        sender_overrides = patch.get("sender_overrides", {})
        context_overrides = patch.get("context_overrides", {})
        if not isinstance(text_overrides, dict) or not isinstance(sender_overrides, dict) or not isinstance(context_overrides, dict):
            raise ValueError(f"{case_id}: overrides must be objects")
        for message_id, text in text_overrides.items():
            if message_id not in by_id:
                raise ValueError(f"{case_id}: unknown message ID {message_id}")
            if not isinstance(text, str):
                raise ValueError(f"{case_id}: message text override must be a string")
            by_id[message_id]["text"] = text
        for message_id, sender in sender_overrides.items():
            if message_id not in by_id:
                raise ValueError(f"{case_id}: unknown message ID {message_id}")
            if not isinstance(sender, str):
                raise ValueError(f"{case_id}: sender override must be a string")
            by_id[message_id]["sender"] = sender
        if ("chat_type" in context_overrides
                and context_overrides["chat_type"] != request["context"]["chat_type"]):
            raise ValueError(f"{case_id}: channel cannot change within a family")
        request["context"].update(deepcopy(context_overrides))
        expanded = {"case_id": case_id, "request": request, "expected": deepcopy(expected)}
        if involvement is not None:
            expanded["involvement"] = involvement
        if "previous_message_counts" in case:
            expanded["previous_message_counts"] = deepcopy(case["previous_message_counts"])
        yield expanded


def variant_axes(context):
    """Return axes of compatible context overrides."""
    states = context.get("is_saved_contact")
    names = context.get("chat_name")
    contact_sweep = (context.get("chat_type") == "private"
                     and "is_saved_contact" in context
                     and (isinstance(states, list) or isinstance(names, list)))
    if (context.get("chat_type") == "private" and states is True
            and not isinstance(names, list) and (not isinstance(names, str) or not names.strip())):
        raise ValueError("A saved-contact variant requires a nonblank chat_name")
    axes = []
    for key, values in context.items():
        if contact_sweep and key in ("is_saved_contact", "chat_name"):
            continue
        if isinstance(values, list):
            if not values:
                raise ValueError("Variant lists cannot be empty")
            axes.append([{key: value} for value in values])

    if contact_sweep:
        states = states if isinstance(states, list) else [states]
        names = names if isinstance(names, list) else [names]
        if not states or not names:
            raise ValueError("Variant lists cannot be empty")
        if any(value is not None and type(value) is not bool for value in states):
            raise ValueError("Contact variants must be true, false or null")
        if True in states and any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("A saved-contact variant requires a nonblank chat_name")
        # Names expand only for saved contacts; unsaved and unknown each get one null.
        axes.append([
            {"is_saved_contact": state, "chat_name": name}
            for state in states
            for name in (names if state is True else [None])
        ])
    return axes


def expand_variants(case):
    """Expand context axes, keeping contact state and saved names coupled."""
    request = case["request"]
    axes = variant_axes(request["context"])
    history = request.get("previous_messages", [])
    counts = case.get("previous_message_counts")
    if "previous_message_counts" in case:
        if (request["context"]["chat_type"] != "private"
                or not isinstance(counts, list) or not counts
                or any(type(n) is not int or not 0 <= n <= min(20, len(history)) for n in counts)
                or len(counts) != len(set(counts))):
            raise ValueError("Invalid private context sweep: use unique counts within available history, up to 20")
    else:
        counts = [None]
    for values, count in product(product(*axes), counts):
        overrides = {key: value for item in values for key, value in item.items()}
        variant = deepcopy(request)
        variant["context"].update(overrides)
        labels = [f"{key}={json.dumps(value, ensure_ascii=False)}"
                  for key, value in overrides.items()]
        if count is not None:
            variant["previous_messages"] = deepcopy(history[-count:] if count else [])
            labels.append(f"previous_messages={count}")
        yield ", ".join(labels) or "base", variant


def evidence_matches(expected, evidence_ids):
    """Required evidence must be present; only approved optional IDs may be added."""
    if "required_evidence_ids" in expected:
        required = set(expected["required_evidence_ids"])
        optional = set(expected["optional_evidence_ids"])
    else:
        # Older cases with an exact list continue to work.
        required = set(expected["evidence_message_ids"])
        optional = set()
    actual = set(evidence_ids)
    return (len(actual) == len(evidence_ids)
            and required <= actual <= required | optional)


async def evaluate(case, prompt, engine):
    rows = []
    expected = case["expected"]
    for label, request in expand_variants(case):
        try:
            payload = validate_request(case, request)
            result = await engine.analyze(payload, prompt=prompt)
        except ProviderError as exc:
            rows.append({"variant": label, "error": str(exc)})
            continue
        actual = result.decision.model_dump()
        rows.append({
            "variant": label, "actual": actual, "model": result.model,
            "latency_ms": result.latency_ms,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "decision": actual["parent_should_know"] == expected["parent_should_know"],
            "evidence": evidence_matches(expected, actual["evidence_message_ids"]),
        })
    return rows


def confusion_matrix(expected, rows):
    counts = dict(TP=0, FN=0, FP=0, TN=0, errors=0)
    for row in rows:
        if "error" in row:
            counts["errors"] += 1
            continue
        actual = row["actual"]["parent_should_know"]
        counts[("T" if expected == actual else "F") + ("P" if actual else "N")] += 1
    return counts


def aggregate_confusion_matrix(results):
    counts = dict(TP=0, FN=0, FP=0, TN=0, errors=0)
    for case, rows in results:
        for key, value in confusion_matrix(case["expected"]["parent_should_know"], rows).items():
            counts[key] += value
    return counts


def expected_evidence_label(expected):
    if "required_evidence_ids" in expected:
        required = ", ".join(expected["required_evidence_ids"]) or "[]"
        optional = ", ".join(expected["optional_evidence_ids"]) or "[]"
        return f"required: {required}; optional: {optional}"
    return ", ".join(expected["evidence_message_ids"]) or "[]"


def show_results(results):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = Console()
    counts = aggregate_confusion_matrix(results)
    total = sum(len(rows) for _, rows in results)
    title = results[0][0]["case_id"] if len(results) == 1 else f"{len(results)} cases — Combined"
    matrix = Table(title=f"{title} — Binary confusion matrix (n={total-counts['errors']})", show_lines=True)
    matrix.add_column("Ground truth ↓ / Prediction →", style="bold")
    matrix.add_column("Positive", justify="center")
    matrix.add_column("Negative", justify="center")
    def cell(key, color):
        return Text(f"{key}  {counts[key]}", style=f"bold {color}")
    matrix.add_row("Positive", cell("TP", "green"), cell("FN", "red"))
    matrix.add_row("Negative", cell("FP", "red"), cell("TN", "green"))
    console.print(matrix)

    # Dataset labels are metadata only, never supplied to the model.
    by_category = {}
    for case, rows in results:
        label = case.get("scenario_category", "unassigned")
        by_category.setdefault(label, []).append((case, rows))
    breakdown = Table(title="Decision performance by dataset category")
    for name in ("Dataset category", "TP", "FN", "FP", "TN", "Errors"):
        breakdown.add_column(name)
    for label, subset in sorted(by_category.items()):
        result = aggregate_confusion_matrix(subset)
        breakdown.add_row(label, *(str(result[k]) for k in ("TP", "FN", "FP", "TN", "errors")))
    console.print(breakdown)

    by_involvement = {}
    for case, rows in results:
        if "involvement" in case:
            by_involvement.setdefault(case["involvement"], []).append((case, rows))
    if by_involvement:
        breakdown = Table(title="Decision performance by group involvement")
        for column in ("Involvement", "TP", "FN", "FP", "TN", "Errors"):
            breakdown.add_column(column)
        for level in ("none", "indirect", "direct"):
            if level in by_involvement:
                result = aggregate_confusion_matrix(by_involvement[level])
                breakdown.add_row(level, *(str(result[k]) for k in ("TP", "FN", "FP", "TN", "errors")))
        console.print(breakdown)

    details = Table(title="Variant results")
    columns = ["Case", "Variant", "Decision"]
    columns.extend(["Evidence (required/optional)", "Latency", "Tokens in/out"])
    for name in columns:
        details.add_column(name)
    def verdict(ok, expected):
        return Text("PASS" if ok else f"Expected: {expected}", style="green" if ok else "yellow")
    for case, rows in results:
        for row in rows:
            expected = case["expected"]
            if "error" in row:
                details.add_row(case["case_id"], row["variant"], Text("ERROR", style="red"), *("—" for _ in columns[3:]))
                continue
            actual = row["actual"]
            details.add_row(
                case["case_id"], row["variant"],
                Text(str(actual["parent_should_know"]) + " / ") + verdict(row["decision"], expected["parent_should_know"]),
                Text((", ".join(actual["evidence_message_ids"]) or "[]") + " / ") + verdict(row["evidence"], expected_evidence_label(expected)),
                f"{row['latency_ms']} ms", f"{row['input_tokens']}/{row['output_tokens']}",
            )
    console.print(details)
    for case, rows in results:
        console.print("Expected:", Text(case["case_id"], style="bold"), Text(json.dumps(case["expected"], ensure_ascii=False)))
        for row in rows:
            console.print(Text(row["variant"], style="bold"), Text(row["error"] if "error" in row else row["actual"]["reason"]))
    models = sorted({row["model"] for _, rows in results for row in rows if "model" in row})
    console.print(f"Models: {', '.join(models) or 'none'} | Cases: {len(results)} | Operational errors: {counts['errors']}/{total}")
    console.print("Variants may be correlated; not an estimate of production accuracy.")


def discover_cases(paths):
    """Accept JSON files and recursively scan directories, once per file."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    found = {}
    for item in paths:
        path = Path(item)
        if path.is_dir():
            matches = sorted(p for p in path.rglob("*.json") if p.is_file())
        elif path.is_file() and path.suffix.lower() == ".json":
            matches = [path]
        else:
            raise SystemExit(f"Not a case JSON file or directory: {path}")
        if not matches:
            raise SystemExit(f"No case JSON files found in {path}")
        for match in matches:
            found.setdefault(match.resolve(), match)
    if not found:
        raise SystemExit("No cases selected")
    return list(found.values())


def load_cases(paths, prompt_path=None):
    """Validate selection before any upstream calls and resolve prompts by channel."""
    loaded = []
    seen = set()
    for path in discover_cases(paths):
        document = json.loads(path.read_text(encoding="utf-8"))
        try:
            cases = list(expand_family(document))
        except ValueError as exc:
            raise SystemExit(f"{path}: {exc}") from None
        for case in cases:
            if case.get("expected") is None or type(case["expected"].get("parent_should_know")) is not bool:
                raise SystemExit(f"{case['case_id']}: ground truth pending; not scored")
            if case["case_id"] in seen:
                raise SystemExit(f"Duplicate case ID: {case['case_id']}")
            seen.add(case["case_id"])
            channel = case["request"]["context"]["chat_type"]
            if channel not in ("private", "group", "newsletter"):
                raise SystemExit(f"Unknown channel in {case['case_id']}: {channel}")
            case["scenario_category"] = path.parent.name if path.parent.parent.name == channel else "unassigned"
            prompt = Path(prompt_path).read_text(encoding="utf-8") if prompt_path is not None else ANALYZERS[channel].PROMPT
            # Validate variant axes before spending tokens.
            try:
                for _, request in expand_variants(case):
                    validate_request(case, request)
            except ValueError as exc:
                raise SystemExit(f"{case['case_id']}: {exc}") from None
            loaded.append((case, prompt))
    return loaded


def exit_status(results):
    if any("error" in row for _, rows in results for row in rows):
        return 2
    return 0 if all(row["decision"] and row["evidence"] for _, rows in results for row in rows) else 1


async def run(case_paths, prompt_path=None, verbose=False):
    loaded = load_cases(case_paths, prompt_path)
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not configured")
    results = []
    async with httpx.AsyncClient(timeout=60) as client:
        provider = OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                  model=os.environ["OPENAI_MODEL"])
        engine = AnalysisEngine(provider)
        for case, prompt in loaded:
            if verbose:
                print(case["case_id"] + "\nPROMPT:\n" + prompt)
                for label, request in expand_variants(case):
                    payload = validate_request(case, request)
                    print(label + "\n" + model_input_json(payload))
            rows = await evaluate(case, prompt, engine)
            results.append((case, rows))
    show_results(results)
    return exit_status(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="*", default=[ROOT / "cases"],
                        help="case JSON files or directories (recursive); default: all cases")
    parser.add_argument("--prompt", type=Path, help="override the channel's prompt")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.cases, args.prompt, args.verbose))


if __name__ == "__main__":
    raise SystemExit(main())

