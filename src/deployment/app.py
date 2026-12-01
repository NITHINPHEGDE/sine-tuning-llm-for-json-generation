"""
src/deployment/app.py
Step 18 — Local structured extraction API powered by FastAPI + Ollama.

Endpoints:
  GET  /health   — check API & Ollama model availability
  POST /extract  — extract JSON from text according to a dynamic JSON schema

Run locally:
  uvicorn src.deployment.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal

import ollama
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.metrics import is_json_valid, is_schema_compliant

(ROOT_DIR / "logs").mkdir(exist_ok=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT_DIR / "logs" / "api.log", mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger("extract_api")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("EXTRACTION_MODEL", "qwen2.5-1.5b-structured")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))

SYSTEM_PROMPTS = {
    "zero-shot": (
        "You are a structured data extraction assistant. "
        "Extract information from the user's text exactly according to the provided JSON schema. "
        "Return ONLY a valid JSON object — no explanation, no markdown fences, no extra text. "
        "Set any field to null if the information is not explicitly stated in the text."
    ),
    "constrained": (
        "You are a strict JSON extraction engine. "
        "You MUST output ONLY a single raw JSON object that conforms 100% to the provided schema. "
        "No prose, no markdown, no comments, no extra keys. "
        "Missing fields MUST be null."
    ),
}

app = FastAPI(
    title="Structured Extraction LLM API",
    description="Dynamic JSON structured extraction powered by fine-tuned Qwen2.5-1.5B + Ollama.",
    version="1.0.0",
)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Unstructured input text.")
    schema_: dict[str, Any] = Field(..., alias="schema", description="Target JSON schema DSL.")
    mode: Literal["zero-shot", "constrained"] = Field(
        default="constrained",
        description="Prompting mode ('constrained' gives highest unseen-schema compliance).",
    )

    model_config = {"populate_by_name": True}


class AutoExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Unstructured input text / prompt (no schema required).")


class ExtractResponse(BaseModel):
    success: bool
    data: dict[str, Any] | list[Any] | None = None
    schema_compliant: bool = False
    compliance_error: str | None = None
    latency_ms: float
    model: str
    error: str | None = None


def _get_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_URL, timeout=120.0)


@app.get("/health")
def health() -> dict[str, Any]:
    """Verify Ollama connectivity and whether the configured model is available."""
    try:
        client = _get_client()
        tags = client.list()
        names = [m.model for m in tags.models]
        loaded = any(n == MODEL_NAME or n.startswith(f"{MODEL_NAME}:") for n in names)
        return {
            "status": "ok" if loaded else "model_missing",
            "model": MODEL_NAME,
            "ollama_url": OLLAMA_URL,
            "available_models": names,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {exc}") from exc


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    """Extract structured JSON from unstructured text according to the provided schema."""
    schema_str = json.dumps(req.schema_, indent=2, ensure_ascii=False)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[req.mode]},
        {"role": "user", "content": f"Schema:\n{schema_str}\n\nText:\n{req.text}"},
    ]
    kwargs: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "options": {
            "temperature": 0.0,
            "top_p": 1.0,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
    }
    if req.mode == "constrained":
        kwargs["format"] = "json"

    t0 = time.perf_counter()
    try:
        response = _get_client().chat(**kwargs)
        raw_text = response.message.content.strip()
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        log.error(f"/extract failed (ollama error) | latency_ms={latency_ms} | err={exc}")
        raise HTTPException(status_code=502, detail=f"Ollama inference error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    json_ok, parsed = is_json_valid(raw_text)
    if not json_ok:
        log.warning(f"/extract invalid JSON | mode={req.mode} | latency_ms={latency_ms}")
        return ExtractResponse(
            success=False,
            data=None,
            schema_compliant=False,
            compliance_error="Invalid JSON output",
            latency_ms=latency_ms,
            model=MODEL_NAME,
            error=f"Model returned invalid JSON: {raw_text[:200]}",
        )

    compliant, comp_err = is_schema_compliant(parsed, req.schema_)
    log.info(
        f"/extract ok={compliant} | mode={req.mode} | latency_ms={latency_ms} | "
        f"err={comp_err or 'none'}"
    )
    return ExtractResponse(
        success=compliant,
        data=parsed,
        schema_compliant=compliant,
        compliance_error=comp_err or None,
        latency_ms=latency_ms,
        model=MODEL_NAME,
        error=None if compliant else comp_err,
    )


@app.post("/prompt-to-json", response_model=ExtractResponse)
def prompt_to_json(req: AutoExtractRequest) -> ExtractResponse:
    """Convert raw text/prompt into a structured JSON object without requiring a schema."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a structured data extraction assistant. "
                "Convert the user's text into a clean, well-structured JSON object capturing all key facts. "
                "Return ONLY valid JSON — no explanation, no markdown fences."
            ),
        },
        {"role": "user", "content": req.text},
    ]
    t0 = time.perf_counter()
    try:
        response = _get_client().chat(
            model=MODEL_NAME,
            messages=messages,
            format="json",
            options={
                "temperature": 0.0,
                "top_p": 1.0,
                "num_ctx": NUM_CTX,
                "num_predict": NUM_PREDICT,
            },
        )
        raw_text = response.message.content.strip()
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        log.error(f"/prompt-to-json failed (ollama error) | latency_ms={latency_ms} | err={exc}")
        raise HTTPException(status_code=502, detail=f"Ollama inference error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    json_ok, parsed = is_json_valid(raw_text)
    log.info(f"/prompt-to-json ok={json_ok} | latency_ms={latency_ms}")
    return ExtractResponse(
        success=json_ok,
        data=parsed if json_ok else None,
        schema_compliant=json_ok,
        compliance_error=None if json_ok else "Invalid JSON output",
        latency_ms=latency_ms,
        model=MODEL_NAME,
        error=None if json_ok else f"Model returned invalid JSON: {raw_text[:200]}",
    )

