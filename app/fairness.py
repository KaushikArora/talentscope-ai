from typing import Any, Dict, List


def evaluate_four_fifths_fairness(
    ranked_results: List[Dict[str, Any]],
    shortlist_threshold: float = 40.0,
) -> Dict[str, Any]:
    """
    Evaluate equal-employment 4/5ths (80%) adverse-impact rule across synthetic cohorts.
    If selection rate of any group is < 80% of the highest-selected group, flag for review.
    """
    cohort_stats: Dict[str, Dict[str, int]] = {}
    for item in ranked_results:
        cohort = item["cohort_group"]
        bucket = cohort_stats.setdefault(cohort, {"total": 0, "shortlisted": 0})
        bucket["total"] += 1
        if item["final_score"] >= shortlist_threshold:
            bucket["shortlisted"] += 1

    rates: Dict[str, float] = {
        c: (v["shortlisted"] / v["total"] if v["total"] > 0 else 0.0)
        for c, v in cohort_stats.items()
    }
    max_rate = max(rates.values()) if rates else 0.0
    min_rate = min(rates.values()) if rates else 0.0
    impact_ratio = round((min_rate / max_rate), 3) if max_rate > 0 else 1.0

    return {
        "shortlist_threshold": shortlist_threshold,
        "cohort_selection_rates": {k: round(v, 3) for k, v in rates.items()},
        "disparate_impact_ratio": impact_ratio,
        "passes_four_fifths_rule": impact_ratio >= 0.80,
    }


def generate_recruiter_rubric(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Structured skills-based screening rubric with mandatory recruiter-in-the-loop signoff."""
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
