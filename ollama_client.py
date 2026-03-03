from typing import Any, Dict, List, Optional

import requests

from json_utils import extract_json

DEFAULT_BASE_URL = "http://localhost:11434"


def chat(
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: int = 300,
    format: Optional[str] = None,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if options:
        payload["options"] = options
    if format:
        payload["format"] = format

    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]
