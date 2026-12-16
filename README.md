# TalentScope AI — Responsible AI Hiring, Semantic Matching & Fairness Audit Engine

**Responsible-by-Design** AI hiring workbench for **Government & Healthcare** roles with **500 seeded synthetic candidates**, switchable **TF-IDF / Embeddings (`all-MiniLM-L6-v2` + offline fallback) / Hybrid** ranking, **per-component explainability**, **4/5ths fairness auditing + bias mitigation**, **JWT RBAC**, **PII rejection**, and a **persistent SHA-256 hash-chained audit log**.

## Architecture

```mermaid
flowchart LR
  UI["Interactive Demo UI (GET /)"] -->|JWT Bearer| API["FastAPI Backend (Render)"]
  API -->|PII Guard| SEC["assert_no_pii()"]
  API -->|Switchable Scorer| MATCH["TF-IDF / MiniLM Embeddings / Hybrid"]
  SYN["500 Synthetic Anonymised Profiles"] --> MATCH
  MATCH --> FAIR["4/5ths Fairness + Parity Mitigation"]
  FAIR --> AUDIT["SQLite/PostgreSQL SHA-256 Audit Chain"]
```

## Responsible-by-Design Checklist

| Standard | Code File | Test Name |
| --- | --- | --- |
| **Fairness testing (80% rule + counterfactual)** | `app/fairness.py` | `test_10_fairness_warns_on_small_group_size`, `test_11_biased_scenario_fails_80_rule_and_mitigation_passes`, `test_09_counterfactual_swapping_cohort_leaves_scores_unchanged` |
| **Explainable & auditable ranking** | `app/matcher.py`, `app/audit.py` | `test_08_explainability_components_sum_to_final_score`, `test_12_persistent_audit_chain_detects_tampering` |
| **Government-contractor security (RBAC, CORS, env secrets, CI)** | `app/security.py`, `app/main.py`, `.github/workflows/ci.yml` | `test_03_login_rejects_invalid_credentials`, `test_04_rbac_enforces_auditor_only_on_audit_endpoints` |
| **Synthetic / anonymised data only (Zero PII)** | `app/synthetic_data.py`, `app/security.py` | `test_01_health_reports_500_synthetic_candidates_and_10_jds`, `test_05_pii_guard_rejects_email_phone_aadhaar`, `test_06_match_endpoint_rejects_pii_with_422` |

## Model Card

- **Scorers**: Switchable between `tfidf`, `embeddings` (`sentence-transformers/all-MiniLM-L6-v2` with deterministic offline hash-projection fallback), and `hybrid` (`0.5 * tfidf + 0.5 * embeddings`).
- **Score Formula**: `final_score = 0.45 * semantic + 0.40 * skill_coverage + 0.15 * experience_fit`.
- **Intended Use**: Decision-support ranking with mandatory **recruiter-in-the-loop** signoff. Never used for autonomous hiring/rejection.
- **Evaluation (`scripts/evaluate.py`)**: Run `PYTHONPATH=. python scripts/evaluate.py` across the 10 labeled Government/Healthcare JDs and 500 synthetic candidates to compute `nDCG@10` and `Precision@5` for all 3 modes:

| Scoring Mode | Metric Protocol | Command |
| --- | --- | --- |
| `tfidf` | `nDCG@10` & `Precision@5` over 10 JDs / 500 candidates | `PYTHONPATH=. python scripts/evaluate.py` |
| `embeddings` | `nDCG@10` & `Precision@5` (`all-MiniLM-L6-v2` / fallback) | `PYTHONPATH=. python scripts/evaluate.py` |
| `hybrid` | `nDCG@10` & `Precision@5` (`0.5 * tfidf + 0.5 * emb`) | `PYTHONPATH=. python scripts/evaluate.py` |

## Running Tests & Security Scans

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -v --cov=app --cov-fail-under=85 --cov-report=term-missing tests
bandit -r app -ll
pip-audit
```

## Limitations

- **Synthetic Benchmark**: The 500 candidate profiles and 10 JDs are deterministically generated for zero-PII compliance and do not represent real applicant distributions.
- **Offline Embedding Fallback**: On constrained environments (such as Render free tier) where `DISABLE_SENTENCE_TRANSFORMERS=true`, the embeddings scorer uses a deterministic 128-d hash projection rather than `all-MiniLM-L6-v2`.
- **In-Memory Demo Credentials**: Demo JWT accounts (`recruiter@talentscope.dev`, `auditor@talentscope.dev`) are static for evaluation; production deployments should integrate an external IdP.
