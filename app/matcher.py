import math
import re
from typing import Dict, List, Tuple
import numpy as np

from .synthetic_data import SyntheticCandidate

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight semantic synonym expansion so context/meaning matches beyond exact keywords
SEMANTIC_EXPANSIONS = {
    "nlp": ["embeddings", "llm", "text", "clinical"],
    "search": ["retrieval", "vector", "ranking", "embeddings"],
    "compliance": ["audit", "hipaa", "security", "anonymisation", "clearance"],
    "data": ["sql", "etl", "postgresql", "pipelines"],
    "ai": ["llm", "embeddings", "agents", "nlp", "document"],
}


def _tokenize_with_context(text: str) -> List[str]:
    tokens = TOKEN_RE.findall(text.lower())
    expanded = list(tokens)
    for tok in tokens:
        expanded.extend(SEMANTIC_EXPANSIONS.get(tok, []))
    return expanded


def compute_tfidf_cosine(query_text: str, doc_texts: List[str]) -> List[float]:
    """Compute TF-IDF cosine similarity across a corpus without external model downloads."""
    docs_tokens = [_tokenize_with_context(d) for d in doc_texts]
    query_tokens = _tokenize_with_context(query_text)
    vocab = sorted({t for doc in docs_tokens + [query_tokens] for t in doc})
    if not vocab:
        return [0.0] * len(doc_texts)

    idx = {term: i for i, term in enumerate(vocab)}
    n_docs = len(docs_tokens) + 1
    df = np.zeros(len(vocab))
    for doc in docs_tokens + [query_tokens]:
        for term in set(doc):
            df[idx[term]] += 1.0
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    def vec(tokens: List[str]) -> np.ndarray:
        tf = np.zeros(len(vocab))
        for t in tokens:
            tf[idx[t]] += 1.0
        v = tf * idf
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    q_vec = vec(query_tokens)
    scores = []
    for doc in docs_tokens:
        d_vec = vec(doc)
        scores.append(float(np.dot(q_vec, d_vec)))
    return scores


def rank_candidates_explainable(
    job_description: str,
    required_skills: List[str],
    min_experience_years: int,
    candidates: List[SyntheticCandidate],
) -> List[Dict]:
    """
    Rank candidates using semantic similarity + skill coverage + experience alignment.
    Produces an explainable, auditable breakdown and never uses cohort_group in scoring.
    """
    corpus = [
        f"{c.domain} {' '.join(c.skills)} {' '.join(c.credentials)} {c.summary_text}"
        for c in candidates
    ]
    semantic_scores = compute_tfidf_cosine(f"{job_description} {' '.join(required_skills)}", corpus)
    req_lower = {s.lower() for s in required_skills}

    ranked: List[Dict] = []
    for cand, sem in zip(candidates, semantic_scores):
        cand_lower = {s.lower() for s in cand.skills}
        matched = sorted(req_lower & cand_lower)
        missing = sorted(req_lower - cand_lower)
        skill_score = len(matched) / max(len(req_lower), 1)
        exp_score = min(cand.years_experience / max(min_experience_years, 1), 1.0)

        final_score = round((0.45 * sem + 0.40 * skill_score + 0.15 * exp_score) * 100.0, 2)
        ranked.append(
            {
                "candidate_id": cand.candidate_id,
                "anonymized_alias": cand.anonymized_alias,
                "domain": cand.domain,
                "cohort_group": cand.cohort_group,
                "final_score": final_score,
                "explainability": {
                    "semantic_similarity_pct": round(sem * 100.0, 2),
                    "skill_match_pct": round(skill_score * 100.0, 2),
                    "experience_fit_pct": round(exp_score * 100.0, 2),
                    "matched_skills": matched,
                    "missing_skills": missing,
                    "years_experience": cand.years_experience,
                },
            }
        )

    ranked.sort(key=lambda r: r["final_score"], reverse=True)
    return ranked
