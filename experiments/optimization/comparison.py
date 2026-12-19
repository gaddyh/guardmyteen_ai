"""Repeated offline comparisons; related variants are not independent observations."""
from collections import Counter, defaultdict

from experiments.optimization.metric import compare_results


def repeated_comparison(items, baseline_prompt, candidate_prompt, model, key, repeats, *, assess):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    baseline, candidate = {}, {}
    rounds = []
    for r in range(1, repeats + 1):
        # Alternate the order of the two complete passes to reduce time/order bias.
        prompts = (("baseline", baseline_prompt), ("candidate", candidate_prompt))
        if r % 2 == 0:
            prompts = prompts[::-1]
        outcomes = {}
        for name, prompt in prompts:
            print(f"Round {r}/{repeats}: {name} ({len(items)} calls)", flush=True)
            outcomes[name] = assess(items, prompt, model, key)
        rounds.append({"round": r, **compare_results(outcomes["baseline"], outcomes["candidate"])})
        for name, rows in (("baseline", baseline), ("candidate", candidate)):
            rows.update({f"r{r}: {case}": value for case, value in outcomes[name].items()})
    result = compare_results(baseline, candidate)
    result["rounds"] = rounds
    result["repeats"] = repeats
    case_families = {f"r{r}: {i.key}": i.family for r in range(1, repeats + 1) for i in items}
    result["by_family"] = {
        family: compare_results(
            {k: v for k, v in baseline.items() if case_families[k] == family},
            {k: v for k, v in candidate.items() if case_families[k] == family},
        ) for family in sorted({i.family for i in items})
    }
    # Group involvement is evaluation metadata only, never part of a model call.
    levels = {f"r{r}: {i.key}": getattr(i, "involvement", None)
              for r in range(1, repeats + 1) for i in items}
    if any(levels.values()):
        result["by_involvement"] = {
            level: compare_results(
                {k: v for k, v in baseline.items() if (levels[k] or "unannotated") == level},
                {k: v for k, v in candidate.items() if (levels[k] or "unannotated") == level},
            ) for level in ("none", "indirect", "direct", "unannotated")
            if level in {v or "unannotated" for v in levels.values()}
        }
    result["accuracy"] = {
        arm: accuracy(result[arm]) for arm in ("baseline", "candidate")
    }
    result["family_macro_accuracy"] = {
        arm: sum(accuracy(f[arm]) for f in result["by_family"].values()) / len(result["by_family"])
        for arm in ("baseline", "candidate")
    }
    # Guard against replacing an aggregate gain with regression in family-balanced scoring.
    result["passes_safety_gate"] &= (
        result["family_macro_accuracy"]["candidate"] >= result["family_macro_accuracy"]["baseline"]
    )
    return result


def accuracy(counts):
    # Errors remain separate and are not TNs; denominator includes attempted calls.
    total = sum(counts[k] for k in ("TP", "TN", "FP", "FN", "errors"))
    return (counts["TP"] + counts["TN"]) / total if total else 0.0


def family_scores(items, scores):
    if len(items) != len(scores):
        raise ValueError("Validation-score length differs from validation order")
    groups = defaultdict(list)
    for item, score in zip(items, scores):
        groups[item.family].append(float(score))
    by_family = {f: sum(s) / len(s) for f, s in sorted(groups.items())}
    return by_family, sum(by_family.values()) / len(by_family)


def family_sizes(items):
    return dict(sorted(Counter(i.family for i in items).items()))


def show_comparison(report, *, title="A/B comparison", candidate_label="B"):
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=title)
    for column in ("Arm", "TP", "FN", "FP", "TN", "Errors", "Evidence", "Accuracy", "Family macro"):
        table.add_column(column)
    for arm in ("baseline", "candidate"):
        c = report[arm]
        table.add_row(arm, *(str(c[k]) for k in ("TP", "FN", "FP", "TN", "errors", "evidence_pass")),
                      f"{report['accuracy'][arm]:.1%}", f"{report['family_macro_accuracy'][arm]:.1%}")
    console.print(table)
    families = Table(title="Decision by family (all repetitions)")
    for column in ("Family", "A TP/FN/FP/TN", f"{candidate_label} TP/FN/FP/TN", "A Accuracy", f"{candidate_label} Accuracy"):
        families.add_column(column)
    for name, f in report["by_family"].items():
        a, b = f["baseline"], f["candidate"]
        fmt = lambda c: "/".join(str(c[k]) for k in ("TP", "FN", "FP", "TN"))
        families.add_row(name, fmt(a), fmt(b), f"{accuracy(a):.1%}", f"{accuracy(b):.1%}")
    console.print(families)
    if report.get("by_involvement"):
        involvement = Table(title="Decision by group involvement (all repetitions)")
        for column in ("Involvement", "A TP/FN/FP/TN", f"{candidate_label} TP/FN/FP/TN", "A errors", f"{candidate_label} errors"):
            involvement.add_column(column)
        for level, f in report["by_involvement"].items():
            a, b = f["baseline"], f["candidate"]
            fmt = lambda c: "/".join(str(c[k]) for k in ("TP", "FN", "FP", "TN"))
            involvement.add_row(level, fmt(a), fmt(b), str(a["errors"]), str(b["errors"]))
        console.print(involvement)
    rounds = Table(title="Each repetition")
    for column in ("Round", "A TP/FN/FP/TN", f"{candidate_label} TP/FN/FP/TN", "A errors", f"{candidate_label} errors"):
        rounds.add_column(column)
    for r in report["rounds"]:
        fmt = lambda c: "/".join(str(c[k]) for k in ("TP", "FN", "FP", "TN"))
        rounds.add_row(str(r["round"]), fmt(r["baseline"]), fmt(r["candidate"]),
                       str(r["baseline"]["errors"]), str(r["candidate"]["errors"]))
    console.print(rounds)
    console.print("Repeated correlated variants: not a production accuracy estimate.")

