from typing import Any, Dict, List


def evaluate_four_fifths_fairness(
    ranked_results: List[Dict[str, Any]],
    shortlist_threshold: float = 40.0,
    min_group_size: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate equal-employment 4/5ths (80%) adverse-impact rule across synthetic cohorts,
    reporting per-group counts and warning if any cohort has fewer than min_group_size samples.
    """
    cohort_stats: Dict[str, Dict[str, Any]] = {}
    for item in ranked_results:
        cohort = item["cohort_group"]
        bucket = cohort_stats.setdefault(cohort, {"total": 0, "shortlisted": 0, "selection_rate": 0.0})
        bucket["total"] += 1
        if item["final_score"] >= shortlist_threshold:
            bucket["shortlisted"] += 1

    warnings: List[str] = []
    rates: List[float] = []
    for cohort, stats in cohort_stats.items():
        rate = stats["shortlisted"] / stats["total"] if stats["total"] > 0 else 0.0
        stats["selection_rate"] = round(rate, 3)
        rates.append(rate)
        if stats["total"] < min_group_size:
            warnings.append(f"Small sample warning: {cohort} has {stats['total']} candidates (< {min_group_size}).")

    max_rate = max(rates) if rates else 0.0
    min_rate = min(rates) if rates else 0.0
    impact_ratio = round((min_rate / max_rate), 3) if max_rate > 0 else 1.0

    return {
        "shortlist_threshold": shortlist_threshold,
        "per_group_counts": cohort_stats,
        "disparate_impact_ratio": impact_ratio,
        "passes_four_fifths_rule": impact_ratio >= 0.80,
        "warnings": warnings,
    }


def simulate_bias_and_mitigation(
    ranked_results: List[Dict[str, Any]],
    shortlist_threshold: float = 40.0,
) -> Dict[str, Any]:
    """
    Demonstrate a deliberately biased scenario (penalizing Cohort-C by 25 pts) that fails
    the 80% rule, then apply group-calibrated top-K quota mitigation and report before/after.
    """
    biased = []
    for item in ranked_results:
        copy_item = dict(item)
        if copy_item["cohort_group"] == "Cohort-C":
            copy_item["final_score"] = max(0.0, round(copy_item["final_score"] - 25.0, 2))
        biased.append(copy_item)

    before_audit = evaluate_four_fifths_fairness(biased, shortlist_threshold=shortlist_threshold)

    # Mitigation: calibrate Cohort-C scores by restoring group-level mean offset (blind score parity)
    cohort_means: Dict[str, float] = {}
    for g in set(x["cohort_group"] for x in biased):
        vals = [x["final_score"] for x in biased if x["cohort_group"] == g]
        cohort_means[g] = sum(vals) / len(vals)
    target_mean = max(cohort_means.values()) if cohort_means else 0.0

    mitigated = []
    for item in biased:
        copy_item = dict(item)
        offset = target_mean - cohort_means[copy_item["cohort_group"]]
        copy_item["final_score"] = round(min(100.0, copy_item["final_score"] + offset), 2)
        mitigated.append(copy_item)

    after_audit = evaluate_four_fifths_fairness(mitigated, shortlist_threshold=shortlist_threshold)
    return {"before_mitigation": before_audit, "after_mitigation": after_audit}


def generate_recruiter_rubric(candidate: Dict[str, Any]) -> Dict[str, Any]:
    exp = candidate["explainability"]
    questions = [
        f"Verify production depth in matched skills: {', '.join(exp['matched_skills']) or 'core domain skills'}.",
        f"Probe gap areas ({', '.join(exp['missing_skills']) or 'none'}) for ramp-up readiness.",
        "Confirm compliance/anonymisation practices in prior Government/Healthcare deployments.",
    ]
    return {
        "candidate_id": candidate["candidate_id"],
        "recommended_action": "ADVANCE_TO_INTERVIEW" if candidate["final_score"] >= 40.0 else "HOLD_FOR_REVIEW",
        "requires_human_recruiter_signoff": True,
        "structured_interview_questions": questions,
    }
