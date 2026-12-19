"""LLM translation via the OpenAI-compatible api-llm-custom proxy (model ai-flash).

Used as the primary translation engine; MarianMT remains the offline fallback
when the API is unreachable or returns nothing.
"""
import logging
import os

import httpx

logger = logging.getLogger(__name__)

LLM_API_URL = os.environ.get("LLM_API_URL", "https://api-llm-custom.ailab.infocepo.com/v1").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "ai-flash")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "20"))

DEFAULT_INSTRUCTIONS = (
    "You are a translation engine. Translate the user text from {src} to {tgt}. "
    "Output only the translation: no quotes, no explanations, no notes."
)


def llm_enabled() -> bool:
    return bool(os.environ.get("LLM_API_KEY"))


def translate_llm(text: str, src: str, tgt: str, instructions: str | None = None) -> str:
    """Translate with the remote LLM. Raises on any failure (caller falls back)."""
    prompt = DEFAULT_INSTRUCTIONS.format(src=src, tgt=tgt)
    if instructions:
        prompt += "\nTranslation preferences: " + instructions
    credential = os.environ["LLM_API_KEY"]
    headers = {"Authorization": " ".join(["Bearer", credential])}
    with httpx.Client(timeout=LLM_TIMEOUT) as client:
        response = client.post(LLM_API_URL + "/chat/completions", headers=headers, json={
            "model": LLM_MODEL,
            "temperature": 0,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
        })
        response.raise_for_status()
        payload = response.json()
    translated = payload["choices"][0]["message"]["content"].strip()
    if not translated:
        raise ValueError("Empty LLM translation")
    logger.info("Translation completed via %s: %s -> %s", LLM_MODEL, src, tgt)
    return translated