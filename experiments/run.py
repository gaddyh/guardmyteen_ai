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
import time

import httpx

from guardmyteen_ai.contracts import CHANNEL_CATEGORIES
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent


DIALOGUE_VARIANTS = {"neg": False, "boundary_neg": False, "pos": True, "boundary_pos": True}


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
        if name not in DIALOGUE_VARIANTS:
            raise ValueError(f"{case_id}: unknown dialogue variant")
        if not isinstance(patch, dict) or set(patch) - {"text_overrides", "context_overrides", "expected"}:
            raise ValueError(f"{case_id}: invalid variant fields")
        if "expected" not in patch:
            raise ValueError(f"{case_id}: each variant requires its own expected output")
        expected = patch["expected"]
        if expected is not None and (not isinstance(expected, dict)
                or expected.get("parent_should_know") is not DIALOGUE_VARIANTS[name]):
            raise ValueError(f"{case_id}: expected decision must match the variant suffix")

        request = deepcopy(case["request"])
        messages = request.get("previous_messages", []) + request["latest_messages"]
        by_id = {message["id"]: message for message in messages}
        if len(by_id) != len(messages):
            raise ValueError(f"{case_id}: duplicate message IDs in base request")
        text_overrides = patch.get("text_overrides", {})
        context_overrides = patch.get("context_overrides", {})
        if not isinstance(text_overrides, dict) or not isinstance(context_overrides, dict):
            raise ValueError(f"{case_id}: overrides must be objects")
        for message_id, text in text_overrides.items():
            if message_id not in by_id:
                raise ValueError(f"{case_id}: unknown message ID {message_id}")
            if not isinstance(text, str):
                raise ValueError(f"{case_id}: message text override must be a string")
            by_id[message_id]["text"] = text
        if ("chat_type" in context_overrides
                and context_overrides["chat_type"] != request["context"]["chat_type"]):
            raise ValueError(f"{case_id}: channel cannot change within a family")
        request["context"].update(deepcopy(context_overrides))
        yield {"case_id": case_id, "request": request, "expected": deepcopy(expected)}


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
    for values in product(*axes):
        overrides = {key: value for item in values for key, value in item.items()}
        variant = deepcopy(request)
        variant["context"].update(overrides)
        label = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}"
                          for key, value in overrides.items()) or "base"
        yield label, variant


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


async def evaluate(case, prompt, provider, *, with_category=False):
    rows = []
    expected = case["expected"]
    for label, request in expand_variants(case):
        start = time.monotonic()
        try:
            result = await provider.complete(
                prompt=prompt, data=json.dumps(request, ensure_ascii=False),
                channel=request["context"]["chat_type"], with_category=with_category,
            )
        except ProviderError as exc:
            rows.append({"variant": label, "error": str(exc)})
            continue
        actual = result.decision.model_dump()
        rows.append({
            "variant": label, "actual": actual, "model": result.model,
            "latency_ms": round((time.monotonic() - start) * 1000),
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "decision": actual["parent_should_know"] == expected["parent_should_know"],
            **({"category": actual["category"] == expected["category"]} if with_category else {}),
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


def category_confusion_matrix(results):
    """Count expected → predicted categories, including null, excluding errors."""
    counts = {}
    labels = set()
    for case, rows in results:
        expected = case["expected"]["category"]
        labels.add(expected)
        for row in rows:
            if "error" in row:
                continue
            predicted = row["actual"]["category"]
            labels.add(predicted)
            pair = (expected, predicted)
            counts[pair] = counts.get(pair, 0) + 1
    ordered = sorted(label for label in labels if label is not None)
    if None in labels:
        ordered.append(None)
    return ordered, counts


def category_label(category):
    return "null" if category is None else category


def expected_evidence_label(expected):
    if "required_evidence_ids" in expected:
        required = ", ".join(expected["required_evidence_ids"]) or "[]"
        optional = ", ".join(expected["optional_evidence_ids"]) or "[]"
        return f"required: {required}; optional: {optional}"
    return ", ".join(expected["evidence_message_ids"]) or "[]"


def show_results(results, *, with_category=False):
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

    if with_category:
        category_codes = {
            "suspicious_contact": "SC", "harassment_and_violence": "HV",
            "social_exclusion": "SE", "exploitation_and_coercion": "EC",
            "privacy_exposure": "PE", "emotional_distress": "ED",
            "harmful_content": "HC", None: "null",
        }
        labels, category_counts = category_confusion_matrix(results)
        category_matrix = Table(title=f"{title} — Category confusion matrix (n={sum(category_counts.values())})",
                                show_lines=True)
        category_matrix.add_column("Ground truth ↓ / Prediction →", style="bold")
        for label in labels:
            category_matrix.add_column(category_codes.get(label, category_label(label)), justify="center")
        for expected in labels:
            cells = []
            for predicted in labels:
                count = category_counts.get((expected, predicted), 0)
                color = "dim" if count == 0 else ("bold green" if expected == predicted else "bold red")
                cells.append(Text(str(count), style=color))
            row_label = f"{category_codes.get(expected, category_label(expected))} — {category_label(expected)}" if expected is not None else "null"
            category_matrix.add_row(row_label, *cells)
        console.print(category_matrix)
    else:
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

    details = Table(title="Variant results")
    columns = ["Case", "Variant", "Decision"]
    if with_category:
        columns.append("Category")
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
                *([Text(str(actual["category"]) + " / ") + verdict(row["category"], category_label(expected["category"]))] if with_category else []),
                Text((", ".join(actual["evidence_message_ids"]) or "[]") + " / ") + verdict(row["evidence"], expected_evidence_label(expected)),
                f"{row['latency_ms']} ms", f"{row['input_tokens']}/{row['output_tokens']}",
            )
    console.print(details)
    for case, rows in results:
        console.print("Expected:", Text(case["case_id"], style="bold"), Text(json.dumps(case["expected"], ensure_ascii=False)))
        for row in rows:
            console.print(Text(row["variant"], style="bold"), Text(row["error"] if "error" in row else row["actual"]["reason"]))
    models = sorted({row["model"] for _, rows in results for row in rows if "model" in row})
    console.print(f"Mode: {'with category' if with_category else 'without category'}")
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


def load_cases(paths, prompt_path=None, *, with_category=False):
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
            expected = case["expected"]
            if (expected["parent_should_know"] and expected.get("category") not in CHANNEL_CATEGORIES[channel]
                    or not expected["parent_should_know"] and expected.get("category") is not None):
                raise SystemExit(f"{case['case_id']}: expected category violates channel contract")
            category = path.parent.name
            case["scenario_category"] = category if category in CHANNEL_CATEGORIES[channel] else (expected.get("category") or "unassigned")
            prompt_name = f"{channel}.txt" if with_category else f"{channel}_no_category.txt"
            selected_prompt = Path(prompt_path) if prompt_path is not None else ROOT / "prompts" / prompt_name
            if not selected_prompt.is_file():
                raise SystemExit(f"Missing prompt for {case['case_id']}: {selected_prompt}")
            prompt = selected_prompt.read_text(encoding="utf-8")
            # Validate variant axes before spending tokens.
            try:
                variant_axes(case["request"]["context"])
            except ValueError as exc:
                raise SystemExit(f"{case['case_id']}: {exc}") from None
            loaded.append((case, prompt))
    return loaded


def exit_status(results):
    if any("error" in row for _, rows in results for row in rows):
        return 2
    return 0 if all(row["decision"] and row.get("category", True) and row["evidence"] for _, rows in results for row in rows) else 1


async def run(case_paths, prompt_path=None, verbose=False, *, with_category=False):
    loaded = load_cases(case_paths, prompt_path, with_category=with_category)
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not configured")
    results = []
    async with httpx.AsyncClient(timeout=60) as client:
        provider = OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                  model=os.environ["OPENAI_MODEL"])
        for case, prompt in loaded:
            if verbose:
                print(case["case_id"] + "\nPROMPT:\n" + prompt)
                for label, request in expand_variants(case):
                    print(label + "\n" + json.dumps(request, ensure_ascii=False, indent=2))
            rows = await evaluate(case, prompt, provider, with_category=with_category)
            results.append((case, rows))
    show_results(results, with_category=with_category)
    return exit_status(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="*", default=[ROOT / "cases"],
                        help="case JSON files or directories (recursive); default: all cases")
    parser.add_argument("--prompt", type=Path, help="override the channel's prompt")
    parser.add_argument("--with-category", action="store_true", help="run the original category-output baseline")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.cases, args.prompt, args.verbose, with_category=args.with_category))


if __name__ == "__main__":
    raise SystemExit(main())
