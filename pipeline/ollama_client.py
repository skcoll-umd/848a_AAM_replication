"""Thin wrapper around the Ollama /api/generate endpoint."""

import requests
import json


OLLAMA_BASE_URL = "http://localhost:11435"


def generate(
    model: str,
    prompt: str,
    temperature: float = 0.0,
    system: str | None = None,
    timeout: int = 900,
    max_tokens: int | None = None,
    think: bool | None = None,
) -> str:
    """Call Ollama and return the response text.

    max_tokens: cap on generated tokens (paper Appendix A: 50 for ratings).
    think: False disables a model's reasoning mode; None leaves the model default.
    num_ctx is reduced from the model default (262k) since our prompts are short.

    Raises requests.HTTPError on non-2xx responses.
    """
    options = {"temperature": temperature, "num_ctx": 4096}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    payload: dict = {"model": model, "prompt": prompt, "stream": False, "options": options}
    if think is not None:
        payload["think"] = think
    if system:
        payload["system"] = system

    resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=timeout)
    if resp.status_code == 400 and "think" in resp.text:
        # Model doesn't support the think option: retry without it
        payload.pop("think", None)
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["response"].strip()


def list_models() -> list[str]:
    """Return locally available model names."""
    resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
    resp.raise_for_status()
    return [m["name"] for m in resp.json().get("models", [])]
