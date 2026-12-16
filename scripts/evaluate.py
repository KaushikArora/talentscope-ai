"""Evaluate nDCG@10 and Precision@5 across 10 labeled JDs and 500 synthetic candidates."""
import math
from typing import List

from app.matcher import ScoringMode, rank_candidates_explainable
from app.synthetic_data import LABELED_EVAL_JDS, SYNTHETIC_CANDIDATES


def precision_at_k(relevances: List[int], k: int = 5) -> float:
    return sum(relevances[:k]) / k


def ndcg_at_k(relevances: List[int], k: int = 10) -> float:
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_mode(mode: ScoringMode) -> tuple[float, float]:
    ndcgs, p5s = [], []
    for jd in LABELED_EVAL_JDS:
        out = rank_candidates_explainable(
            job_description=jd["job_description"],
            required_skills=jd["required_skills"],
            min_experience_years=jd["min_experience_years"],
            candidates=SYNTHETIC_CANDIDATES,
            scoring_mode=mode,
        )
        req = set(jd["required_skills"])
        cand_map = {c.candidate_id: c for c in SYNTHETIC_CANDIDATES}
        rels = [
            1 if (cand_map[r["candidate_id"]].domain == jd["domain"] and len(set(cand_map[r["candidate_id"]].skills) & req) >= 3) else 0
            for r in out["ranked_candidates"]
        ]
        ndcgs.append(ndcg_at_k(rels, 10))
        p5s.append(precision_at_k(rels, 5))
    return round(sum(ndcgs) / len(ndcgs), 4), round(sum(p5s) / len(p5s), 4)


if __name__ == "__main__":
    for m in ("tfidf", "embeddings", "hybrid"):
        ndcg10, p5 = evaluate_mode(m)  # type: ignore[arg-type]
        print(f"{m:12s} | nDCG@10={ndcg10:.4f} | Precision@5={p5:.4f}")
