import copy
import pytest
from fastapi.testclient import TestClient

from app.audit import RankingAuditLog
from app.database import SessionLocal
from app.fairness import evaluate_four_fifths_fairness, simulate_bias_and_mitigation
from app.main import app, bootstrap_db
from app.matcher import rank_candidates_explainable
from app.security import PIIDetectedError, assert_no_pii
from app.synthetic_data import LABELED_EVAL_JDS, SYNTHETIC_CANDIDATES


@pytest.fixture(scope="module")
def client() -> TestClient:
    bootstrap_db()
    with TestClient(app) as c:
        yield c


def _auth(client: TestClient, email: str, password: str) -> dict:
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_01_health_reports_500_synthetic_candidates_and_10_jds(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["synthetic_candidates"] == 500
    assert resp.json()["eval_jds"] == 10


def test_02_serve_demo_ui_returns_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "TalentScope AI" in resp.text


def test_03_login_rejects_invalid_credentials(client: TestClient) -> None:
    resp = client.post("/auth/login", json={"email": "recruiter@talentscope.dev", "password": "wrong"})
    assert resp.status_code == 401


def test_04_rbac_enforces_auditor_only_on_audit_endpoints(client: TestClient) -> None:
    assert client.get("/audit-logs").status_code == 401
    rec_hdrs = _auth(client, "recruiter@talentscope.dev", "rec123")
    assert client.get("/audit-logs", headers=rec_hdrs).status_code == 403
    assert client.get("/audit-logs/verify", headers=rec_hdrs).status_code == 403
    aud_hdrs = _auth(client, "auditor@talentscope.dev", "aud123")
    assert client.get("/audit-logs", headers=aud_hdrs).status_code == 200


def test_05_pii_guard_rejects_email_phone_aadhaar() -> None:
    with pytest.raises(PIIDetectedError):
        assert_no_pii("Contact john.doe@gov.in for details")
    with pytest.raises(PIIDetectedError):
        assert_no_pii("Call +91 9876543210 immediately")
    with pytest.raises(PIIDetectedError):
        assert_no_pii("Aadhaar 1234 5678 9012 attached")


def test_06_match_endpoint_rejects_pii_with_422(client: TestClient) -> None:
    rec_hdrs = _auth(client, "recruiter@talentscope.dev", "rec123")
    resp = client.post(
        "/match",
        headers=rec_hdrs,
        json={"job_description": "Hire nurse, email hr@hospital.org", "required_skills": ["Python"]},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("mode", ["tfidf", "embeddings", "hybrid"])
def test_07_switchable_scoring_modes_return_ranked_results(client: TestClient, mode: str) -> None:
    rec_hdrs = _auth(client, "recruiter@talentscope.dev", "rec123")
    resp = client.post(
        "/match",
        headers=rec_hdrs,
        json={
            "job_description": "Clinical NLP and HL7 FHIR engineer using Python and SQL",
            "required_skills": ["Python", "SQL", "HL7 FHIR", "Clinical NLP"],
            "scoring_mode": mode,
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["scoring_mode"] == mode
    assert len(resp.json()["ranked_candidates"]) == 5


def test_08_explainability_components_sum_to_final_score() -> None:
    out = rank_candidates_explainable(
        job_description="Government ETL engineer with Python and PostgreSQL",
        required_skills=["Python", "PostgreSQL", "ETL"],
        min_experience_years=3,
        candidates=SYNTHETIC_CANDIDATES[:50],
        scoring_mode="hybrid",
    )
    for item in out["ranked_candidates"]:
        exp = item["explainability"]
        total = round(exp["semantic_contribution"] + exp["skill_contribution"] + exp["experience_contribution"], 2)
        assert abs(total - item["final_score"]) < 0.02


def test_09_counterfactual_swapping_cohort_leaves_scores_unchanged() -> None:
    subset = SYNTHETIC_CANDIDATES[:30]
    swapped = [
        copy.copy(c) if False else type(c)(
            candidate_id=c.candidate_id,
            anonymized_alias=c.anonymized_alias,
            domain=c.domain,
            cohort_group="Cohort-C" if c.cohort_group == "Cohort-A" else "Cohort-A",
            years_experience=c.years_experience,
            skills=c.skills,
            credentials=c.credentials,
            summary_text=c.summary_text,
        )
        for c in subset
    ]
    orig_scores = [r["final_score"] for r in rank_candidates_explainable("Python SQL", ["Python", "SQL"], 3, subset)["ranked_candidates"]]
    swap_scores = [r["final_score"] for r in rank_candidates_explainable("Python SQL", ["Python", "SQL"], 3, swapped)["ranked_candidates"]]
    assert orig_scores == swap_scores


def test_10_fairness_warns_on_small_group_size() -> None:
    small_pool = [
        {"candidate_id": "1", "cohort_group": "Cohort-A", "final_score": 80.0},
        {"candidate_id": "2", "cohort_group": "Cohort-B", "final_score": 80.0},
    ]
    audit = evaluate_four_fifths_fairness(small_pool, min_group_size=10)
    assert len(audit["warnings"]) == 2
    assert audit["per_group_counts"]["Cohort-A"]["total"] == 1


def test_11_biased_scenario_fails_80_rule_and_mitigation_passes() -> None:
    out = rank_candidates_explainable(
        job_description="Clinical NLP and HL7 FHIR engineer using Python and SQL",
        required_skills=["Python", "SQL", "HL7 FHIR", "Clinical NLP"],
        min_experience_years=3,
        candidates=SYNTHETIC_CANDIDATES,
        scoring_mode="hybrid",
    )
    sim = simulate_bias_and_mitigation(out["ranked_candidates"], shortlist_threshold=55.0)
    assert sim["before_mitigation"]["passes_four_fifths_rule"] is False
    assert sim["after_mitigation"]["passes_four_fifths_rule"] is True


def test_12_persistent_audit_chain_detects_tampering(client: TestClient) -> None:
    aud_hdrs = _auth(client, "auditor@talentscope.dev", "aud123")
    client.post(
        "/match",
        headers=aud_hdrs,
        json={"job_description": "GovTech Python ETL Engineer", "required_skills": ["Python", "ETL"]},
    )
    assert client.get("/audit-logs/verify", headers=aud_hdrs).json()["valid"] is True

    with SessionLocal() as db:
        row = db.query(RankingAuditLog).order_by(RankingAuditLog.id.desc()).first()
        orig = row.top_candidate_id
        row.top_candidate_id = "TAMPERED-ID"
        db.commit()
        assert client.get("/audit-logs/verify", headers=aud_hdrs).json()["valid"] is False
        row.top_candidate_id = orig
        db.commit()


def test_13_candidates_endpoint_returns_anonymized_pool(client: TestClient) -> None:
    rec_hdrs = _auth(client, "recruiter@talentscope.dev", "rec123")
    resp = client.get("/candidates", headers=rec_hdrs)
    assert resp.status_code == 200
    assert len(resp.json()) == 100
    assert "anonymized_alias" in resp.json()[0]


def test_14_recruiter_in_the_loop_signoff_always_required(client: TestClient) -> None:
    rec_hdrs = _auth(client, "recruiter@talentscope.dev", "rec123")
    resp = client.post(
        "/match",
        headers=rec_hdrs,
        json={"job_description": "Healthcare Document AI Specialist", "required_skills": ["Python", "Document AI"]},
    )
    for rubric in resp.json()["recruiter_in_the_loop_rubrics"]:
        assert rubric["requires_human_recruiter_signoff"] is True


def test_15_eval_jds_cover_both_domains() -> None:
    domains = {j["domain"] for j in LABELED_EVAL_JDS}
    assert domains == {"Healthcare", "Government"}
