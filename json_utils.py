import json
import re
from typing import Any, Dict, List, Optional


def _strip_code_fences(text: str) -> str:
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    return text.replace("```", "").strip()


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2019", "'")
        .replace("\u2018", "'")
    )


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _find_first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def extract_json(text: str) -> Dict[str, Any]:
    """
    Best-effort JSON extractor. Accepts raw model output and returns a dict.
    Raises ValueError if no JSON object can be parsed.
    """
    text = _normalize_quotes(_strip_code_fences((text or "").strip()))

    candidates: List[str] = [text, _remove_trailing_commas(text)]

    extracted = _find_first_json_object(text)
    if extracted:
        candidates.extend([extracted, _remove_trailing_commas(extracted)])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue

    raise ValueError("Failed to parse JSON from model output: no valid JSON found")

