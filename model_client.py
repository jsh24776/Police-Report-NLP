import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

import requests


Message = Dict[str, str]
ProviderName = Literal["groq", "ollama"]


DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
DEFAULT_GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:7b-instruct-q4_0")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def _normalize_api_key(key: str) -> str:
    k = (key or "").strip()
    if len(k) >= 2 and ((k[0] == '"' and k[-1] == '"') or (k[0] == "'" and k[-1] == "'")):
        k = k[1:-1].strip()
    return k


@dataclass(frozen=True)
class ModelClientConfig:
    provider: ProviderName
    model: str
    api_key: str = ""
    base_url: str = ""
    timeout_s: int = 120
    max_retries: int = 4


def _default_provider() -> ProviderName:
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "ollama"


def get_model_client_config(
    *,
    provider: Optional[ProviderName] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> ModelClientConfig:
    provider_final: ProviderName = provider or _default_provider()

    if provider_final == "groq":
        api_key = _normalize_api_key(os.getenv("GROQ_API_KEY", ""))
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Set it in your environment or switch provider=ollama."
            )
        return ModelClientConfig(
            provider="groq",
            model=model or DEFAULT_GROQ_MODEL,
            api_key=api_key,
            base_url=base_url or DEFAULT_GROQ_BASE_URL,
            timeout_s=int(os.getenv("GROQ_TIMEOUT_S", "120")),
            max_retries=int(os.getenv("GROQ_MAX_RETRIES", "8")),
        )

    return ModelClientConfig(
        provider="ollama",
        model=model or DEFAULT_OLLAMA_MODEL,
        api_key="",
        base_url=base_url or DEFAULT_OLLAMA_BASE_URL,
        timeout_s=int(os.getenv("OLLAMA_TIMEOUT_S", "300")),
        max_retries=int(os.getenv("OLLAMA_MAX_RETRIES", "2")),
    )


def _sleep_backoff(attempt: int, *, min_s: float = 2.0, cap_s: float = 30.0) -> None:
    # Exponential backoff + jitter; tuned for Groq free-tier rate limits.
    # attempt=0 -> ~2s, 1 -> ~4s, 2 -> ~8s, 3 -> ~16s (capped)
    base = min(cap_s, max(min_s, min_s * (2**attempt)))
    time.sleep(base + random.random() * 0.5)


def _safe_response_text(resp: requests.Response, limit: int = 800) -> str:
    try:
        text = resp.text or ""
    except Exception:
        return ""
    text = " ".join(text.split())
    return text[:limit]


def _extract_http_error_message(resp: requests.Response) -> str:
    try:
        data = resp.json()
    except Exception:
        return _safe_response_text(resp)

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
        msg = data.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    return _safe_response_text(resp)


def _groq_chat_via_sdk(
    *,
    cfg: ModelClientConfig,
    messages: List[Message],
    temperature: float,
    top_p: float,
    max_tokens: Optional[int],
    json_mode: bool,
) -> str:
    from groq import Groq  # type: ignore

    client = Groq(api_key=cfg.api_key)
    kwargs: Dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    # JSON mode is best-effort; not all SDK versions expose response_format.
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _groq_chat_via_http(
    *,
    cfg: ModelClientConfig,
    messages: List[Message],
    temperature: float,
    top_p: float,
    max_tokens: Optional[int],
    json_mode: bool,
) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=cfg.timeout_s,
    )
    if resp.status_code == 429:
        retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After") or ""
        retry_after = str(retry_after).strip()
        if retry_after:
            raise RuntimeError(f"rate_limited:{retry_after}")
        raise RuntimeError("rate_limited")
    if resp.status_code >= 400:
        msg = _extract_http_error_message(resp)
        raise RuntimeError(f"bad_request ({resp.status_code}): {msg}")
    data = resp.json()
    return (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


def chat(
    *,
    messages: List[Message],
    provider: Optional[ProviderName] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> str:
    cfg = get_model_client_config(provider=provider, model=model, base_url=base_url)

    last_err: Optional[Exception] = None
    for attempt in range(cfg.max_retries):
        try:
            if cfg.provider == "ollama":
                from ollama_client import chat as ollama_chat

                # Ollama uses slightly different option keys.
                options: Dict[str, Any] = {"temperature": temperature, "top_p": top_p, "num_ctx": 4096}
                return ollama_chat(
                    model=cfg.model,
                    messages=messages,
                    options=options,
                    base_url=cfg.base_url,
                    timeout=cfg.timeout_s,
                    format="json" if json_mode else None,
                )

            # Groq
            try:
                return _groq_chat_via_sdk(
                    cfg=cfg,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
            except Exception:
                # SDK may be missing or mismatched; fall back to HTTP compatibility endpoint.
                return _groq_chat_via_http(
                    cfg=cfg,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
        except Exception as e:
            last_err = e
            # If response_format/json_mode is rejected, retry once without it.
            err_s = str(e).lower()
            if json_mode and (
                "response_format" in err_s
                or "response format" in err_s
                or "json_object" in err_s
                or "unknown field" in err_s
                or "unrecognized field" in err_s
                or "failed_generation" in err_s
                or "failed to generate json" in err_s
            ):
                json_mode = False
                continue
            err = str(e).strip()
            err_l = err.lower()
            if err == "rate_limited" or err_l.startswith("rate_limited:") or "429" in err_l:
                retry_s: Optional[float] = None
                if err_l.startswith("rate_limited:"):
                    raw = err.split(":", 1)[1].strip()
                    try:
                        retry_s = float(raw)
                    except Exception:
                        retry_s = None
                if retry_s is not None and retry_s > 0:
                    # Some tiers will keep returning the same Retry-After for a while.
                    # Gradually increase the wait across attempts to avoid tight retry loops.
                    scaled = retry_s * (attempt + 1)
                    time.sleep(min(90.0, scaled) + random.random() * 0.75)
                else:
                    _sleep_backoff(attempt)
                continue
            _sleep_backoff(attempt)

    raise RuntimeError(f"Model call failed after retries: {last_err}")


def generate_completion(prompt: str, temperature: float = 0.2) -> str:
    """
    Minimal abstraction required by the app.
    For multi-message usage, call `chat(messages=[...])`.
    """
    return chat(messages=[{"role": "user", "content": prompt}], temperature=temperature, top_p=0.9)
