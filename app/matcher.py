import hashlib
import os
import re
from typing import Dict, List, Literal, Optional
import numpy as np

from .synthetic_data import SyntheticCandidate

ScoringMode = Literal["tfidf", "embeddings", "hybrid"]
TOKEN_RE = re.compile(r"[a-z0-9]+")

SEMANTIC_EXPANSIONS = {
    "nlp": ["embeddings", "llm", "text", "clinical"],
    "search": ["retrieval", "vector", "ranking", "embeddings"],
    "compliance": ["audit", "hipaa", "security", "anonymisation", "clearance"],
    "data": ["sql", "etl", "postgresql", "pipelines"],
    "ai": ["llm", "embeddings", "agents", "nlp", "document"],
}

_ST_MODEL = None
_ST_CHECKED = False


def _get_sentence_transformer():
    """Load sentence-transformers all-MiniLM-L6-v2 when installed and enabled; otherwise return None."""
    global _ST_MODEL, _ST_CHECKED
    if _ST_CHECKED:
        return _ST_MODEL
    _ST_CHECKED = True
    if os.getenv("DISABLE_SENTENCE_TRANSFORMERS", "false").lower() == "true":
        return None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _ST_MODEL = None
    return _ST_MODEL


def _tokenize_with_context(text: str) -> List[str]:
    tokens = TOKEN_RE.findall(text.lower())
    expanded = list(tokens)
    for tok in tokens:
        expanded.extend(SEMANTIC_EXPANSIONS.get(tok, []))
    return expanded


def compute_tfidf_cosine(query_text: str, doc_texts: List[str]) -> List[float]:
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
    return [float(np.dot(q_vec, vec(doc))) for doc in docs_tokens]


def _offline_hash_embedding(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic offline dense vector projection fallback when sentence-transformers is unavailable."""
    vec = np.zeros(dim, dtype=float)
    for tok in _tokenize_with_context(text):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:2], "little") % dim
        sign = 1.0 if (digest[2] % 2 == 0) else -1.0
        vec[bucket] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def compute_embedding_cosine(query_text: str, doc_texts: List[str]) -> tuple[List[float], str]:
    model = _get_sentence_transformer()
    if model is not None:
        q_emb = model.encode([query_text], normalize_embeddings=True)[0]
        d_embs = model.encode(doc_texts, normalize_embeddings=True)
        sims = (d_embs @ q_emb).tolist()
        return [max(0.0, float(s)) for s in sims], "sentence-transformers/all-MiniLM-L6-v2"

    q_vec = _offline_hash_embedding(query_text)
    sims = [max(0.0, float(np.dot(q_vec, _offline_hash_embedding(doc)))) for doc in doc_texts]
    return sims, "offline-hash-embedding-fallback"


def rank_candidates_explainable(
    job_description: str,
    required_skills: List[str],
    min_experience_years: int,
    candidates: List[SyntheticCandidate],
    scoring_mode: ScoringMode = "hybrid",
    weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Rank candidates using switchable TF-IDF / Embeddings / Hybrid semantic similarity,
    skill coverage, and experience alignment. Returns exact additive score components.
    """
    w = weights or {"semantic": 0.45, "skill": 0.40, "experience": 0.15}
    corpus = [
        f"{c.domain} {' '.join(c.skills)} {' '.join(c.credentials)} {c.summary_text}"
        for c in candidates
    ]
    query_full = f"{job_description} {' '.join(required_skills)}"

    tfidf_sims = compute_tfidf_cosine(query_full, corpus) if scoring_mode in {"tfidf", "hybrid"} else [0.0] * len(candidates)
    emb_sims, emb_backend = (
        compute_embedding_cosine(query_full, corpus)
        if scoring_mode in {"embeddings", "hybrid"}
        else ([0.0] * len(candidates), "disabled")
    )

    req_lower = {s.lower() for s in required_skills}
    ranked: List[Dict] = []

    for idx, cand in enumerate(candidates):
        if scoring_mode == "tfidf":
            sem_raw = tfidf_sims[idx]
        elif scoring_mode == "embeddings":
            sem_raw = emb_sims[idx]
        else:
            sem_raw = 0.5 * tfidf_sims[idx] + 0.5 * emb_sims[idx]

        cand_lower = {s.lower() for s in cand.skills}
        matched = sorted(req_lower & cand_lower)
        missing = sorted(req_lower - cand_lower)
        skill_raw = len(matched) / max(len(req_lower), 1)
        exp_raw = min(cand.years_experience / max(min_experience_years, 1), 1.0)

        sem_contrib = round(w["semantic"] * sem_raw * 100.0, 2)
        skill_contrib = round(w["skill"] * skill_raw * 100.0, 2)
        exp_contrib = round(w["experience"] * exp_raw * 100.0, 2)
        final_score = round(sem_contrib + skill_contrib + exp_contrib, 2)

        ranked.append(
            {
                "candidate_id": cand.candidate_id,
                "anonymized_alias": cand.anonymized_alias,
                "domain": cand.domain,
                "cohort_group": cand.cohort_group,
                "final_score": final_score,
                "explainability": {
                    "weights": w,
                    "semantic_contribution": sem_contrib,
                    "skill_contribution": skill_contrib,
                    "experience_contribution": exp_contrib,
                    "matched_skills": matched,
                    "missing_skills": missing,
                    "years_experience": cand.years_experience,
                },
            }
        )

    ranked.sort(key=lambda r: r["final_score"], reverse=True)
    return {"scoring_mode": scoring_mode, "embedding_backend": emb_backend, "ranked_candidates": ranked}
