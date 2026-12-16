from datetime import datetime, timedelta, timezone
import os
import re
from typing import Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt

JWT_SECRET = os.getenv("JWT_SECRET", "talentscope-dev-secret-override-in-prod")
JWT_ALGORITHM = "HS256"

DEMO_USERS: Dict[str, Dict[str, str]] = {
    "recruiter@talentscope.dev": {"password": "rec123", "role": "recruiter", "name": "Priya (Recruiter)"},
    "auditor@talentscope.dev": {"password": "aud123", "role": "auditor", "name": "Vikram (Auditor)"},
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")

security = HTTPBearer(auto_error=False)


class PIIDetectedError(ValueError):
    """Raised when input text contains unredacted PII (email, phone, or Aadhaar-like ID)."""


def assert_no_pii(text: str) -> None:
    if EMAIL_RE.search(text):
        raise PIIDetectedError("PII blocked: email address detected in input.")
    if PHONE_RE.search(text):
        raise PIIDetectedError("PII blocked: phone number detected in input.")
    if AADHAAR_RE.search(text):
        raise PIIDetectedError("PII blocked: 12-digit Aadhaar-like identifier detected in input.")


def create_access_token(email: str, role: str, name: str) -> str:
    payload = {
        "sub": email,
        "role": role,
        "name": name,
        "exp": datetime.now(timezone.utc) + timedelta(hours=8),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, str]:
    if not credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token.")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {"email": payload["sub"], "role": payload["role"], "name": payload.get("name", payload["sub"])}
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {exc}") from exc


def require_auditor(user: Dict[str, str] = Depends(get_current_user)) -> Dict[str, str]:
    if user.get("role") != "auditor":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access restricted to auditor role.")
    return user
