from dataclasses import asdict, dataclass
import random
from typing import Dict, List


@dataclass(frozen=True)
class SyntheticCandidate:
    candidate_id: str
    anonymized_alias: str
    domain: str  # "Healthcare" | "Government"
    cohort_group: str  # Used ONLY for post-hoc fairness auditing, NEVER in scoring
    years_experience: int
    skills: List[str]
    credentials: List[str]
    summary_text: str


HEALTHCARE_SKILL_POOLS = [
    ["Python", "SQL", "HL7 FHIR", "Clinical NLP", "FastAPI", "HIPAA Security"],
    ["Python", "SQL", "Embeddings", "Document AI", "EHR Integration", "Docker"],
    ["Python", "Pandas", "Biostatistics", "Clinical Trials", "PostgreSQL", "Pytest"],
    ["Java", "Spring Boot", "HL7", "RBAC", "Audit Logging", "REST APIs"],
    ["Excel", "Scheduling", "Patient Intake", "Medical Billing"],
]

GOV_SKILL_POOLS = [
    ["Python", "PostgreSQL", "ETL", "Audit Logging", "REST APIs", "Git"],
    ["Python", "SQL", "LLM Agents", "FastAPI", "Vector Search", "Pytest"],
    ["Python", "Document AI", "OCR", "Compliance", "Docker", "AWS"],
    ["TypeScript", "React", "FastAPI", "WCAG Accessibility", "PostgreSQL"],
    ["WordPress", "HTML", "CSS", "Manual Data Entry"],
]

HC_CREDS = ["Registered Health Data Analyst", "Clinical Informatics Cert", "HIPAA Privacy Cert"]
GOV_CREDS = ["Public Sector Security Clearance (Synthetic)", "Azure Administrator Associate", "GovTech Compliance Cert"]
COHORTS = ["Cohort-A", "Cohort-B", "Cohort-C"]


def generate_synthetic_candidates(count: int = 500, seed: int = 42) -> List[SyntheticCandidate]:
    """Deterministically generate 500 anonymized Government & Healthcare candidates with zero PII."""
    rng = random.Random(seed)
    candidates: List[SyntheticCandidate] = []
    for i in range(1, count + 1):
        is_hc = i % 2 == 1
        domain = "Healthcare" if is_hc else "Government"
        pool = rng.choice(HEALTHCARE_SKILL_POOLS if is_hc else GOV_SKILL_POOLS)
        cred = rng.choice(HC_CREDS if is_hc else GOV_CREDS)
        cohort = COHORTS[i % len(COHORTS)]
        exp = rng.randint(1, 9)
        cid = f"SYN-{'HC' if is_hc else 'GOV'}-{i:04d}"
        summary = (
            f"{domain} specialist with {exp} years experience in {', '.join(pool[:4])}. "
            f"Focused on auditable, privacy-preserving public-sector delivery."
        )
        candidates.append(
            SyntheticCandidate(
                candidate_id=cid,
                anonymized_alias=f"Applicant-{i:04d}",
                domain=domain,
                cohort_group=cohort,
                years_experience=exp,
                skills=list(pool),
                credentials=[cred],
                summary_text=summary,
            )
        )
    return candidates


SYNTHETIC_CANDIDATES: List[SyntheticCandidate] = generate_synthetic_candidates(500)


LABELED_EVAL_JDS: List[Dict] = [
    {
        "id": "JD-01",
        "title": "Clinical NLP & HL7 FHIR Engineer",
        "domain": "Healthcare",
        "job_description": "Healthcare Clinical NLP and HL7 FHIR data pipeline engineer using Python, SQL, and HIPAA security.",
        "required_skills": ["Python", "SQL", "HL7 FHIR", "Clinical NLP", "HIPAA Security"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-02",
        "title": "Healthcare Document AI & EHR Specialist",
        "domain": "Healthcare",
        "job_description": "Build Document AI credential verification and EHR integration with embeddings and Docker.",
        "required_skills": ["Python", "SQL", "Embeddings", "Document AI", "EHR Integration"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-03",
        "title": "Biostatistics & Clinical Trials Analyst",
        "domain": "Healthcare",
        "job_description": "Analyze clinical trials data using Python, Pandas, Biostatistics, and PostgreSQL.",
        "required_skills": ["Python", "Pandas", "Biostatistics", "Clinical Trials", "PostgreSQL"],
        "min_experience_years": 2,
    },
    {
        "id": "JD-04",
        "title": "Healthcare Security & RBAC Backend",
        "domain": "Healthcare",
        "job_description": "Java Spring Boot backend for HL7 healthcare APIs with RBAC and audit logging.",
        "required_skills": ["Java", "Spring Boot", "HL7", "RBAC", "Audit Logging"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-05",
        "title": "GovTech Auditable ETL Engineer",
        "domain": "Government",
        "job_description": "Government ETL pipelines in Python and PostgreSQL with audit logging and REST APIs.",
        "required_skills": ["Python", "PostgreSQL", "ETL", "Audit Logging", "REST APIs"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-06",
        "title": "Public Sector Semantic Search & LLM Agent Engineer",
        "domain": "Government",
        "job_description": "Vector search and LLM agents for government procurement workflows using FastAPI and SQL.",
        "required_skills": ["Python", "SQL", "LLM Agents", "FastAPI", "Vector Search"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-07",
        "title": "Government Credential Verification Document AI",
        "domain": "Government",
        "job_description": "Automate licence and clearance verification with Document AI, OCR, Docker, and AWS.",
        "required_skills": ["Python", "Document AI", "OCR", "Compliance", "Docker"],
        "min_experience_years": 3,
    },
    {
        "id": "JD-08",
        "title": "Accessible GovTech Portal Full-Stack",
        "domain": "Government",
        "job_description": "Build WCAG accessible government portals with TypeScript, React, FastAPI, and PostgreSQL.",
        "required_skills": ["TypeScript", "React", "FastAPI", "WCAG Accessibility", "PostgreSQL"],
        "min_experience_years": 2,
    },
    {
        "id": "JD-09",
        "title": "Healthcare & GovTech Python/SQL Generalist",
        "domain": "Healthcare",
        "job_description": "Python and SQL engineer for compliant healthcare data pipelines and automated testing.",
        "required_skills": ["Python", "SQL", "FastAPI", "Pytest"],
        "min_experience_years": 2,
    },
    {
        "id": "JD-10",
        "title": "Government Compliance & Audit API Engineer",
        "domain": "Government",
        "job_description": "Secure REST APIs, Git workflows, and PostgreSQL audit trails for public sector systems.",
        "required_skills": ["Python", "PostgreSQL", "REST APIs", "Audit Logging", "Git"],
        "min_experience_years": 2,
    },
]


def get_anonymized_candidates(limit: int = 100) -> List[Dict]:
    return [asdict(c) for c in SYNTHETIC_CANDIDATES[:limit]]
