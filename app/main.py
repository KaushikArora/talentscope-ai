from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .audit import RankingAuditLog, append_audit_entry, verify_audit_chain
from .database import Base, engine, get_db
from .fairness import evaluate_four_fifths_fairness, generate_recruiter_rubric, simulate_bias_and_mitigation
from .matcher import ScoringMode, rank_candidates_explainable
from .security import DEMO_USERS, PIIDetectedError, assert_no_pii, create_access_token, get_current_user, require_auditor
from .synthetic_data import LABELED_EVAL_JDS, SYNTHETIC_CANDIDATES, get_anonymized_candidates


def bootstrap_db() -> None:
    Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bootstrap_db()
    yield


app = FastAPI(
    title="TalentScope AI — Responsible AI Hiring, Semantic Matching & Fairness Audit Engine",
    version="2.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:8000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


class LoginRequest(BaseModel):
    email: str
    password: str


class MatchRequest(BaseModel):
    job_description: str = Field(..., min_length=10)
    required_skills: List[str] = Field(default_factory=lambda: ["Python", "SQL", "Embeddings", "FastAPI"])
    min_experience_years: int = Field(default=3, ge=0)
    shortlist_threshold: float = Field(default=40.0, ge=0.0, le=100.0)
    scoring_mode: ScoringMode = "hybrid"
    top_k: int = Field(default=20, ge=1, le=500)


@app.get("/", response_class=HTMLResponse)
def serve_demo_ui() -> HTMLResponse:
    ui_path = Path(__file__).resolve().parent / "static" / "index.html"
    return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "talentscope-ai",
        "synthetic_candidates": len(SYNTHETIC_CANDIDATES),
        "eval_jds": len(LABELED_EVAL_JDS),
        "responsible_by_design": True,
    }


@app.post("/auth/login")
def login(body: LoginRequest) -> Dict[str, str]:
    user = DEMO_USERS.get(body.email.strip().lower())
    if not user or user["password"] != body.password:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
    token = create_access_token(body.email.strip().lower(), user["role"], user["name"])
    return {"access_token": token, "token_type": "bearer", "role": user["role"], "name": user["name"]}


@app.get("/candidates")
def list_candidates(_user: Dict[str, str] = Depends(get_current_user)) -> List[Dict[str, Any]]:
    return get_anonymized_candidates(limit=100)


@app.post("/match")
def match_and_audit(
    body: MatchRequest,
    db: Session = Depends(get_db),
    user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, Any]:
    try:
        assert_no_pii(body.job_description)
        for skill in body.required_skills:
            assert_no_pii(skill)
    except PIIDetectedError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    match_out = rank_candidates_explainable(
        job_description=body.job_description,
        required_skills=body.required_skills,
        min_experience_years=body.min_experience_years,
        candidates=SYNTHETIC_CANDIDATES,
        scoring_mode=body.scoring_mode,
    )
    ranked_all = match_out["ranked_candidates"]
    fairness = evaluate_four_fifths_fairness(ranked_all, shortlist_threshold=body.shortlist_threshold)
    bias_demo = simulate_bias_and_mitigation(ranked_all, shortlist_threshold=body.shortlist_threshold)
    rubrics = [generate_recruiter_rubric(r) for r in ranked_all[:3]]

    top_id = ranked_all[0]["candidate_id"] if ranked_all else "NONE"
    audit_row = append_audit_entry(
        db=db,
        actor_email=user["email"],
        actor_role=user["role"],
        scoring_mode=body.scoring_mode,
        top_candidate_id=top_id,
        details={
            "disparate_impact_ratio": fairness["disparate_impact_ratio"],
            "passes_four_fifths_rule": fairness["passes_four_fifths_rule"],
            "embedding_backend": match_out["embedding_backend"],
        },
    )

    return {
        "scoring_mode": match_out["scoring_mode"],
        "embedding_backend": match_out["embedding_backend"],
        "ranked_candidates": ranked_all[: body.top_k],
        "fairness_audit": fairness,
        "bias_mitigation_demo": bias_demo,
        "recruiter_in_the_loop_rubrics": rubrics,
        "audit_entry_hash": audit_row.row_hash,
    }


@app.get("/audit-logs")
def get_audit_logs(
    db: Session = Depends(get_db),
    _user: Dict[str, str] = Depends(require_auditor),
) -> List[Dict[str, Any]]:
    rows = db.execute(select(RankingAuditLog).order_by(RankingAuditLog.id.desc()).limit(50)).scalars().all()
    return [
        {
            "id": r.id,
            "timestamp_utc": r.timestamp_utc,
            "actor_email": r.actor_email,
            "actor_role": r.actor_role,
            "scoring_mode": r.scoring_mode,
            "top_candidate_id": r.top_candidate_id,
            "prev_hash": r.prev_hash,
            "row_hash": r.row_hash,
            "details": json.loads(r.details_json),
        }
        for r in rows
    ]


@app.get("/audit-logs/verify")
def verify_logs(
    db: Session = Depends(get_db),
    _user: Dict[str, str] = Depends(require_auditor),
) -> Dict[str, Any]:
    return verify_audit_chain(db)
