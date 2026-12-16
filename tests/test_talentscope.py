from fastapi.testclient import TestClient

from app.main import app
from app.synthetic_data import SYNTHETIC_CANDIDATES

client = TestClient(app)


def test_health_reports_synthetic_only() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["responsible_by_design"] is True
    assert resp.json()["synthetic_candidates"] == len(SYNTHETIC_CANDIDATES)


def test_semantic_ranking_orders_relevant_healthcare_ai_higher() -> None:
    resp = client.post(
        "/match",
        json={
            "job_description": "Healthcare Clinical NLP and Embeddings Engineer using Python and SQL",
            "required_skills": ["Python", "SQL", "Embeddings", "Clinical NLP"],
            "min_experience_years": 3,
            "shortlist_threshold": 40.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    ranked = body["ranked_candidates"]
    assert ranked[0]["final_score"] > ranked[-1]["final_score"]
    assert "matched_skills" in ranked[0]["explainability"]
    assert body["fairness_audit"]["passes_four_fifths_rule"] is True
    assert body["recruiter_in_the_loop_rubrics"][0]["requires_human_recruiter_signoff"] is True


def test_audit_log_records_hash_chained_match_events() -> None:
    logs = client.get("/audit-logs").json()
    assert len(logs) >= 1
    assert len(logs[0]["entry_hash"]) == 64
