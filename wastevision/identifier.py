"""Tiny-LLM identification layer (optional, never fatal).

After the CNN classifies an image, this layer asks a tiny local LLM
(OpenAI-compatible endpoint, e.g. Ollama serving qwen2.5:1.5b-instruct)
to write ONE short identification line from the CNN's verdict — what the
item appears to be, in category terms, and why it goes in that bin.

Hard rules:
  - The LLM NEVER overrides the CNN category; it only verbalises it.
  - The LLM does not see the photo — the line is grounded only in the
    CNN category, probabilities and the guidance text.
  - ANY failure (endpoint down, timeout, bad JSON, disabled by env)
    falls back silently to a deterministic template line and
    llm_used=False. identify() never raises and never hangs beyond
    the timeout cap (~20 s).

Env:
  LLM_API_URL           default http://127.0.0.1:11434/v1
  LLM_MODEL             default qwen2.5:1.5b-instruct
  LLM_IDENTIFY_ENABLED  default "1"; set "0" to disable the LLM call
  LLM_TIMEOUT_SECONDS   default 20 — raise it on slow local hardware
                        (a 1.5B model on a small CPU can need ~60 s)
"""
from __future__ import annotations

import os

DEFAULT_API_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
TIMEOUT_SECONDS = 20.0


def llm_enabled() -> bool:
    return os.environ.get("LLM_IDENTIFY_ENABLED", "1").strip().lower() not in (
        "0", "false", "no", "off")


def template_identification(result: dict) -> str:
    """Deterministic fallback line, built only from the CNN result."""
    g = result.get("guidance") or {}
    label = g.get("category_label") or result.get("category", "waste")
    action = (g.get("action") or "").strip()
    pct = round(float(result.get("confidence", 0.0)) * 100)
    line = f"This appears to be {label.lower()} — {action.lower()}." if action \
        else f"This appears to be {label.lower()}."
    return f"{line} (CNN confidence {pct}%.)"


def _prompt(result: dict) -> list[dict]:
    g = result.get("guidance") or {}
    probs = result.get("probabilities") or {}
    top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
    top_txt = ", ".join(f"{k} {v * 100:.0f}%" for k, v in top)
    user = (
        f"A CNN classified a waste photo as: {g.get('category_label', result.get('category'))} "
        f"(confidence {float(result.get('confidence', 0)) * 100:.0f}%; top scores: {top_txt}).\n"
        f"Handling guidance: {g.get('action', '')}. {g.get('instruction', '')}\n"
        "Write ONE short sentence (max 30 words) identifying what this item most "
        "likely is, in general category terms (e.g. food/organic scraps, paper and "
        "card, plastic/metal/glass, batteries/chemicals), and why it goes in this "
        "bin. Do not claim you saw the photo. Do not change the category. "
        "No preamble, just the sentence."
    )
    return [
        {"role": "system",
         "content": "You write single-line waste-sorting identifications for a "
                    "collector app. Be brief, factual and grounded only in the "
                    "data given."},
        {"role": "user", "content": user},
    ]


def identify(result: dict, timeout: float | None = None) -> tuple[str, bool]:
    """Return (identification_line, llm_used). Never raises."""
    if timeout is None:
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", TIMEOUT_SECONDS))
        except ValueError:
            timeout = TIMEOUT_SECONDS
    fallback = template_identification(result)
    if not llm_enabled():
        return fallback, False
    try:
        import httpx

        url = os.environ.get("LLM_API_URL", DEFAULT_API_URL).rstrip("/")
        model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        # trust_env=False: the endpoint is local/configured — ambient proxy
        # env vars (e.g. bracketed IPv6 no_proxy entries) crash httpx's URL
        # parser and must not apply here.
        with httpx.Client(trust_env=False,
                          timeout=httpx.Timeout(timeout, connect=2.0)) as client:
            resp = client.post(
                f"{url}/chat/completions",
                json={"model": model, "messages": _prompt(result),
                      "max_tokens": 80, "temperature": 0.3, "stream": False},
            )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        text = " ".join(text.split())  # single line
        if not text:
            return fallback, False
        return text[:300], True
    except Exception:
        return fallback, False
