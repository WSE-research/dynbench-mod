"""Minimal llama.cpp HTTP client shared by this project's lexicon-building
scripts (`scripts/lexicon_tournament.py`, `scripts/generate_lexicon.py`) and
the experiments. No extra dependency: talks to `llama-server`'s
OpenAI-compatible API (`/v1/chat/completions`) directly via the standard
library only, since these are one-off dev-time tools, not part of the
installable package (the project's own "no LLM at runtime" rule for
`textualize.py` -- these scripts prepare lexicon *data*, offline, reviewed
before it's trusted).

The server is llama.cpp's llama-server in router mode (one `llama-server` that
loads the requested model on demand; `GET /v1/models` lists them). Its
address is `LLM_BASE_URL` (default `http://localhost:8080`). `LLM_API_KEY`, if set, is sent as a bearer token
(an OpenAI-compatible proxy may need one; llama-server does
not). The context size and GPU offload are set per model
in the server's presets, not per request.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8080").rstrip("/")
LLM_CHAT_URL = f"{LLM_BASE_URL}/v1/chat/completions"
LLM_API_KEY = os.environ.get("LLM_API_KEY")


class LLMError(RuntimeError):
    pass


def chat(model: str, prompt: str, *, json_mode: bool = True, timeout: float = 600.0,
         temperature: float | None = None, history: list[dict] | None = None) -> str:
    """`chat_full()`'s text only (see there)."""
    return chat_full(model, prompt, json_mode=json_mode, timeout=timeout, temperature=temperature,
                     history=history)["content"]


def chat_full(model: str, prompt: str, *, json_mode: bool = True, timeout: float = 600.0,
              temperature: float | None = None, history: list[dict] | None = None,
              extra: dict | None = None) -> dict:
    """One-shot chat call to a llama.cpp model. Returns the raw response
    text. `enable_thinking: false` (a chat-template argument) disables
    reasoning-trace output on templates that support it (Qwen3); templates
    without the switch ignore it. `json_mode` requests constrained JSON
    decoding (`response_format: json_object`, a grammar in llama.cpp) -- a
    real decoding constraint, not just a suggestion in the prompt.
    `temperature`: the sampling temperature; `None` keeps the server's
    default for the model (from its preset or GGUF). `history`: earlier
    turns (`{"role": "user" | "assistant", "content": ...}`) before
    `prompt`, for a conversation (the SPARQL syntax judge, 2026-11-04).
    `extra`: more request fields, as they are (e.g. `logprobs`,
    `post_sampling_probs`, `cache_prompt`; 2026-11-06).
    Returns `{"content": text, "logprobs": the choice's per-token list or
    None, "timings": llama-server's timings or None}`."""

    payload = {
        "model": model,
        "stream": False,
        "messages": [*(history or []), {"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    payload.update(extra or {})
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    request = urllib.request.Request(LLM_CHAT_URL, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        # llama-server answers errors (unknown model, prompt longer than the
        # context, ...) with an HTTP status and a JSON `error` body.
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise LLMError(f"{model}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        # Not every failure is a `URLError`: a plain socket timeout
        # (`TimeoutError`; observed: `codellama:70b-python` past 600s on a
        # short prompt, 2026-09-19) and a dropped connection
        # (`RemoteDisconnected`, when llama-server restarts mid-request,
        # 2026-10-15) must be caught as an `LLMError` like any other call
        # failure, not left to crash the whole run.
        raise LLMError(
            f"could not reach llama.cpp at {LLM_CHAT_URL} ({exc}) -- is llama-server running on the host?"
        ) from exc
    if "error" in body:
        raise LLMError(f"{model}: {body['error']}")
    choice = body["choices"][0]
    return {"content": choice["message"]["content"] or "",
            "logprobs": (choice.get("logprobs") or {}).get("content"), "timings": body.get("timings")}


def chat_json(model: str, prompt: str, *, timeout: float = 600.0) -> dict:
    """`chat()`, parsed as JSON. Raises `LLMError` (not a bare
    `json.JSONDecodeError`) on malformed output -- "the model didn't follow
    the schema" is a real, scoreable failure for this project's lexicon
    tournament, not something to let crash the caller."""

    raw = chat(model, prompt, json_mode=True, timeout=timeout)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{model} did not return valid JSON: {raw!r}") from exc
