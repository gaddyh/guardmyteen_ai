"""Decision is the search objective; evidence is separate feedback and a release gate."""
from experiments.run import evidence_matches


def score_decision(expected, actual):
    decision_ok = actual["parent_should_know"] == expected["parent_should_know"]
    evidence_ok = evidence_matches(expected, actual["evidence_message_ids"])
    label = ("T" if decision_ok else "F") + ("P" if actual["parent_should_know"] else "N")
    feedback = (
        f"Decision: {label}. Expected parent_should_know={expected['parent_should_know']}, "
        f"actual={actual['parent_should_know']}. Model reason: {actual['reason']}. "
        f"Evidence match={evidence_ok}; actual IDs={actual['evidence_message_ids']}; "
        f"required IDs={expected.get('required_evidence_ids', expected.get('evidence_message_ids', []))}; "
        f"optional IDs={expected.get('optional_evidence_ids', [])}. "
        "Use the approved decision as ground truth. Do not treat evidence mismatch as a decision error."
    )
    return float(decision_ok), evidence_ok, feedback


def compare_results(baseline, candidate):
    """Rows keyed by case+context, with operational errors kept separate."""
    if set(baseline) != set(candidate):
        raise ValueError("Comparison must use identical cases")
    def counts(rows):
        result = dict(TP=0, TN=0, FP=0, FN=0, errors=0, evidence_pass=0)
        for row in rows.values():
            if "error" in row:
                result["errors"] += 1
            else:
                result[row["label"]] += 1
                result["evidence_pass"] += int(row["evidence_ok"])
        return result
    old, new = counts(baseline), counts(candidate)
    new_fns = [key for key in baseline if baseline[key].get("label") == "TP"
               and candidate[key].get("label") == "FN"]
    return {
        "baseline": old, "candidate": new, "new_false_negatives": new_fns,
        "cases": [{"case": key, "baseline": baseline[key], "candidate": candidate[key]}
                  for key in sorted(baseline)],
        "passes_safety_gate": not old["errors"] and not new["errors"]
            and not new_fns and new["FN"] <= old["FN"]
            and new["FP"] <= old["FP"] and new["evidence_pass"] >= old["evidence_pass"],
        "fp_improved": new["FP"] < old["FP"],
    }
