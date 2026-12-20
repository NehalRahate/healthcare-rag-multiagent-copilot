"""HTTP client for the FastAPI RAG/coding service.

Every dashboard data load (prediction, catalog search, stats, submission
mirror) goes through here so views stay thin and tests can stub this
module without a live server. Failures raise :class:`FastAPIUnavailable`
with a human-readable message; the dashboard shows an honest error state
instead of crashing.
"""
from __future__ import annotations

import httpx
from django.conf import settings


class FastAPIUnavailable(Exception):
    """FastAPI is offline or returned an error the user should see."""


def _base() -> str:
    return settings.FASTAPI_BASE_URL.rstrip("/")


def _request(method: str, path: str, **kwargs) -> dict:
    try:
        # trust_env=False: the FastAPI service is local/trusted; ambient
        # HTTP(S)_PROXY variables must not reroute (or break) these calls.
        with httpx.Client(timeout=settings.FASTAPI_TIMEOUT_SECONDS,
                          trust_env=False) as http:
            response = http.request(method, f"{_base()}{path}", **kwargs)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise FastAPIUnavailable(
            f"FastAPI service is not reachable at {_base()}. Start it with "
            "`uvicorn app.main:app --port 8000` and try again."
        ) from exc
    if response.status_code >= 400:
        detail = response.json().get("detail", {}) if _is_json(response) else {}
        message = (detail.get("message") if isinstance(detail, dict)
                   else str(detail)) or response.text[:300]
        raise FastAPIUnavailable(
            f"FastAPI returned {response.status_code}: {message}")
    return response.json()


def _is_json(response: httpx.Response) -> bool:
    return "application/json" in response.headers.get("content-type", "")


def predict_pdf(filename: str, data: bytes) -> dict:
    return _request("POST", "/coding/predict",
                    files={"file": (filename, data, "application/pdf")})


def predict_text(text: str, source_name: str = "pasted-text") -> dict:
    return _request("POST", "/coding/predict-text",
                    json={"text": text, "source_name": source_name})


def search_codes(query: str = "", code_type: str = "") -> dict:
    return _request("GET", "/coding/codes",
                    params={"query": query, "type": code_type})


def submit(payload: dict) -> dict:
    return _request("POST", "/coding/submissions", json=payload)


def stats() -> dict:
    return _request("GET", "/coding/stats")
