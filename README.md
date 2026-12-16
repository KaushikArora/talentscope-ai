# TalentScope AI — Responsible AI Hiring, Semantic Matching & Fairness Audit Engine

**Responsible-by-Design** AI hiring workbench for **Government & Healthcare** roles, featuring semantic TF-IDF/vector candidate ranking, per-skill explainability, equal-employment **4/5ths adverse-impact fairness testing**, **recruiter-in-the-loop** screening rubrics, and **synthetic-only** anonymised candidate data.

## Architecture

```mermaid
flowchart LR
  JD["Job Description + Skills"] --> MATCH["Semantic TF-IDF + Skill/Exp Ranker"]
  SYN["100% Synthetic Anonymised Pool"] --> MATCH
  MATCH --> EXP["Explainable Score Breakdown"]
  EXP --> FAIR["4/5ths Equal-Employment Fairness Audit"]
  EXP --> HITL["Recruiter-in-the-Loop Rubric"]
  FAIR --> AUDIT["SHA-256 Hash-Chained Audit Log"]
```

## Key Capabilities

- **Explainable Semantic Matching (`app/matcher.py`)**: Ranks candidates on contextual similarity, skill coverage, and experience without ever passing demographic `cohort_group` into the scoring function.
- **Equal-Employment Fairness Testing (`app/fairness.py`)**: Computes cohort selection rates and verifies the **4/5ths (`>= 0.80`)** disparate impact threshold.
- **Recruiter-in-the-Loop & Audit Trail (`app/main.py`)**: Generates structured interview rubrics requiring human signoff and logs every ranking run with a SHA-256 hash chain.

## Running Tests

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -v --cov=app --cov-report=term-missing tests
```

## Limitations

- **Synthetic Dataset**: Candidate records are 100% synthetic and anonymised to comply with zero-PII development standards.
- **Lightweight Local Vectorizer**: Uses NumPy TF-IDF + domain synonym expansion for deterministic offline execution; swap `compute_tfidf_cosine` with dense sentence-transformer embeddings for large-scale production corpora.
