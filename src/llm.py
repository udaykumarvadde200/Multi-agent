"""Shared LLM setup, logging, JSON extraction, and runtime override resolver."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

# Prevent third-party HTTP loggers from printing URLs with query-string API keys.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger("tripmate.backend")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "4096"))

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    max_tokens=GROQ_MAX_TOKENS,
)

_ORIGINAL_OBJECTS: dict[str, Any] = {}


def register_default(name: str, obj: Any) -> Any:
    """Record a default function/object so overrides on either local modules or src.backend apply."""
    _ORIGINAL_OBJECTS.setdefault(name, obj)
    return obj


def resolve_dep(name: str, local_value: Any) -> Any:
    """Return an active test/eval override from the local module or src.backend."""
    orig = _ORIGINAL_OBJECTS.get(name)
    if orig is not None and local_value is not orig:
        return local_value
    backend_mod = sys.modules.get("src.backend")
    if backend_mod is not None and hasattr(backend_mod, name):
        candidate = getattr(backend_mod, name)
        if orig is None or candidate is not orig:
            return candidate
    return local_value


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    active_llm = resolve_dep("llm", llm)
    response = active_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _clip_text(value: Any, max_chars: int = 2000) -> str:
    """Bound prompt context size to stay within model token-per-minute limits."""
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...[truncated]"


register_default("llm", llm)
register_default("_llm_text", _llm_text)
register_default("_json_from_llm", _json_from_llm)
