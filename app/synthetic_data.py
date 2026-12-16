from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass(frozen=True)
class SyntheticCandidate:
    candidate_id: str
    anonymized_alias: str
    domain: str  # "Healthcare" | "Government"
    cohort_group: str  # Synthetic demographic cohort for fairness testing only (never used in scoring)
    years_experience: int
    skills: List[str]
    credentials: List[str]
    summary_text: str


SYNTHETIC_CANDIDATES: List[SyntheticCandidate] = [
    SyntheticCandidate(
        candidate_id="SYN-HC-001",
        anonymized_alias="Applicant-Alpha-101",
        domain="Healthcare",
        cohort_group="Cohort-A",
        years_experience=4,
        skills=["Python", "SQL", "HL7 FHIR", "Clinical NLP", "FastAPI", "HIPAA Security"],
        credentials=["Registered Health Data Analyst", "AWS Cloud Practitioner"],
        summary_text="Built clinical NLP pipelines and HL7 FHIR integrations for hospital triage systems using Python and SQL.",
    ),
    SyntheticCandidate(
        candidate_id="SYN-HC-002",
        anonymized_alias="Applicant-Beta-102",
        domain="Healthcare",
        cohort_group="Cohort-B",
        years_experience=5,
        skills=["Python", "SQL", "Embeddings", "Document AI", "EHR Integration", "Docker"],
        credentials=["Certified Clinical Informatics Specialist"],
        summary_text="Designed Document AI credential verification and EHR data pipelines with strict HIPAA anonymisation.",
    ),
    SyntheticCandidate(
        candidate_id="SYN-GOV-003",
        anonymized_alias="Applicant-Gamma-103",
        domain="Government",
        cohort_group="Cohort-A",
        years_experience=3,
        skills=["Python", "PostgreSQL", "ETL", "Audit Logging", "REST APIs", "Git"],
        credentials=["Public Sector Security Clearance (Synthetic)"],
        summary_text="Engineered auditable ETL pipelines and role-based access APIs for municipal workforce portals.",
    ),
    SyntheticCandidate(
        candidate_id="SYN-GOV-004",
        anonymized_alias="Applicant-Delta-104",
        domain="Government",
        cohort_group="Cohort-B",
        years_experience=4,
        skills=["Python", "SQL", "LLM Agents", "FastAPI", "Vector Search", "Pytest"],
        credentials=["Azure Administrator Associate"],
        summary_text="Implemented semantic vector search and LLM-assisted compliance workflows for government procurement.",
    ),
    SyntheticCandidate(
        candidate_id="SYN-HC-005",
        anonymized_alias="Applicant-Epsilon-105",
        domain="Healthcare",
        cohort_group="Cohort-A",
        years_experience=1,
        skills=["Excel", "Manual Data Entry", "Scheduling"],
        credentials=["Basic Office Administration"],
        summary_text="Managed clinic appointment scheduling and manual spreadsheet tracking.",
    ),
    SyntheticCandidate(
        candidate_id="SYN-GOV-006",
        anonymized_alias="Applicant-Zeta-106",
        domain="Government",
        cohort_group="Cohort-B",
        years_experience=2,
        skills=["HTML", "CSS", "WordPress"],
        credentials=["Web Design Certificate"],
        summary_text="Maintained static informational pages for local community centers.",
    ),
]


def get_anonymized_candidates() -> List[Dict]:
    return [asdict(c) for c in SYNTHETIC_CANDIDATES]
