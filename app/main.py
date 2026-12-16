import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .fairness import evaluate_four_fifths_fairness, generate_recruiter_rubric
from .matcher import rank_candidates_explainable
from .synthetic_data import SYNTHETIC_CANDIDATES, get_anonymized_candidates

app = FastAPI(
    title="TalentScope AI — Responsible AI Hiring, Semantic Matching & Fairness Audit Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RANKING_AUDIT_LOG: List[Dict[str, Any]] = []


class MatchRequest(BaseModel):
    job_description: str = Field(..., min_length=10)
    required_skills: List[str] = Field(default_factory=lambda: ["Python", "SQL", "Embeddings", "FastAPI"])
    min_experience_years: int = Field(default=3, ge=0)
    shortlist_threshold: float = Field(default=40.0, ge=0.0, le=100.0)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "talentscope-ai",
        "synthetic_candidates": len(SYNTHETIC_CANDIDATES),
        "responsible_by_design": True,
    }


@app.get("/candidates")
def list_candidates() -> List[Dict[str, Any]]:
    return get_anonymized_candidates()


@app.post("/match")
def match_and_audit(body: MatchRequest) -> Dict[str, Any]:
    ranked = rank_candidates_explainable(
        job_description=body.job_description,
        required_skills=body.required_skills,
        min_experience_years=body.min_experience_years,
        candidates=SYNTHETIC_CANDIDATES,
    )
    fairness = evaluate_four_fifths_fairness(ranked, shortlist_threshold=body.shortlist_threshold)
    rubrics = [generate_recruiter_rubric(r) for r in ranked[:3]]

    prev_hash = RANKING_AUDIT_LOG[-1]["entry_hash"] if RANKING_AUDIT_LOG else "0" * 64
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prev_hash": prev_hash,
        "top_candidate_id": ranked[0]["candidate_id"] if ranked else None,
        "disparate_impact_ratio": fairness["disparate_impact_ratio"],
        "passes_four_fifths_rule": fairness["passes_four_fifths_rule"],
    }
    entry_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["entry_hash"] = entry_hash
    RANKING_AUDIT_LOG.append(payload)

    return {
        "ranked_candidates": ranked,
        "fairness_audit": fairness,
        "recruiter_in_the_loop_rubrics": rubrics,
        "audit_entry_hash": entry_hash,
    }


@app.get("/audit-logs")
def get_audit_logs() -> List[Dict[str, Any]]:
    return list(reversed(RANKING_AUDIT_LOG))
