import hashlib
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from json_utils import extract_json
from model_client import ProviderName, chat
from prompts import CONDENSER_SYSTEM, EXTRACTION_SCHEMA, EXTRACTION_SYSTEM, VALIDATION_SYSTEM


def preprocess(text: str) -> str:
    # Fix common “mojibake” sequences where UTF-8 smart quotes were decoded as cp1252/latin-1.
    # Example: â€œ -> “
    try:
        if "â€" in text or "Ã" in text:
            text = text.encode("latin-1", errors="ignore").decode("utf-8", errors="ignore") or text
    except Exception:
        pass
    text = text.replace("\r", " ").replace("\t", " ")
    text = " ".join(text.split())
    return text.strip()


class Cache:
    def __init__(self, cache_dir: str = ".cache") -> None:
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _key(self, stage: str, payload: str) -> str:
        h = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{stage}_{h}.json")

    def get(self, stage: str, payload: str) -> Optional[Dict[str, Any]]:
        path = self._key(stage, payload)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def set(self, stage: str, payload: str, value: Dict[str, Any]) -> None:
        path = self._key(stage, payload)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=True, indent=2)


def _cache_payload(provider: ProviderName, model: str, base_url: str, system: str, user: str) -> str:
    return json.dumps(
        {
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "system": system,
            "user": user,
        },
        ensure_ascii=True,
        sort_keys=True,
    )


def _repair_json_output(
    raw_output: str,
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
) -> Dict[str, Any]:
    repair_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict JSON repair engine. "
                "Convert the input into a single valid JSON object only. "
                "No markdown, no commentary."
            ),
        },
        {
            "role": "user",
            "content": (
                "Repair this into valid JSON object:\n"
                f"{raw_output}\n\n"
                "Output JSON object only."
            ),
        },
    ]
    repaired = chat(
        provider=provider,
        model=model,
        base_url=base_url,
        messages=repair_messages,
        temperature=0.0,
        top_p=0.9,
        json_mode=True,
    )
    return extract_json(repaired)


def _chat_json_with_retries(
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
    system: str,
    user: str,
    temperature: float,
    top_p: float,
    fallback: Dict[str, Any],
) -> Dict[str, Any]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    raw = chat(
        provider=provider,
        model=model,
        base_url=base_url,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        json_mode=True,
    )
    try:
        return extract_json(raw)
    except ValueError:
        pass

    # Groq can be rate-limited; avoid extra "repair" calls that increase request volume.
    # `extract_json` already does best-effort parsing (code fences, trailing commas, etc.).
    if os.getenv("JSON_PARSE_RETRY", "1").strip() in ("0", "false", "False", "no", "NO"):
        return fallback

    stricter_user = (
        f"{user}\n\n"
        "IMPORTANT: Return only a single valid JSON object. No explanatory text."
    )
    retry_messages = [{"role": "system", "content": system}, {"role": "user", "content": stricter_user}]
    retry_raw = chat(
        provider=provider,
        model=model,
        base_url=base_url,
        messages=retry_messages,
        temperature=0.0,
        top_p=top_p,
        json_mode=True,
    )
    try:
        return extract_json(retry_raw)
    except ValueError:
        return fallback


def summarize_report(
    text: str,
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
    cache: Optional[Cache] = None,
) -> str:
    cleaned = preprocess(text)
    payload = _cache_payload(provider, model, base_url, CONDENSER_SYSTEM, cleaned)
    if cache:
        cached = cache.get("condensed", payload)
        if cached:
            return cached["condensed_summary"]

    messages = [
        {"role": "system", "content": CONDENSER_SYSTEM},
        {"role": "user", "content": cleaned},
    ]
    condensed = chat(
        provider=provider,
        model=model,
        base_url=base_url,
        messages=messages,
        temperature=0.1,
        top_p=0.9,
    )

    if cache:
        cache.set("condensed", payload, {"condensed_summary": condensed})
    return condensed


def extract_structured_data(
    condensed: str,
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
    cache: Optional[Cache] = None,
    source_chunks: Optional[str] = None,
) -> Dict[str, Any]:
    schema_json = json.dumps(EXTRACTION_SCHEMA, ensure_ascii=True)
    user = "Condensed report:\n" f"{condensed}\n\n"
    if source_chunks:
        user += "Source chunks:\n" f"{source_chunks}\n\n"
    user += (
        "Required JSON schema (types only):\n"
        f"{schema_json}\n\n"
        "Return JSON with all keys present. "
        "Use \"NOT STATED\" for missing fields. "
        "Cite source chunk IDs in source_chunk_ids and field_sources."
    )
    payload = _cache_payload(provider, model, base_url, EXTRACTION_SYSTEM, user)
    if cache:
        cached = cache.get("extraction", payload)
        if cached:
            return cached["extracted"]

    extracted = _chat_json_with_retries(
        provider=provider,
        model=model,
        base_url=base_url,
        system=EXTRACTION_SYSTEM,
        user=user,
        temperature=0.1,
        top_p=0.9,
        fallback={},
    )
    extracted = enforce_schema(extracted, EXTRACTION_SCHEMA)
    extracted = enforce_citations(extracted)

    if cache:
        cache.set("extraction", payload, {"extracted": extracted})
    return extracted


def validate_extraction(
    condensed: str,
    extracted: Dict[str, Any],
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
    cache: Optional[Cache] = None,
    source_chunks: Optional[str] = None,
) -> Dict[str, Any]:
    extracted_json = json.dumps(extracted, ensure_ascii=True)
    user = "Condensed report:\n" f"{condensed}\n\n"
    if source_chunks:
        user += "Source chunks:\n" f"{source_chunks}\n\n"
    user += (
        "Extracted JSON:\n"
        f"{extracted_json}\n\n"
        "Return JSON with keys: "
        "confidence_score, hallucinations, contradictions, missing_facts, "
        "uncertain_entries, validation_report."
    )
    payload = _cache_payload(provider, model, base_url, VALIDATION_SYSTEM, user)
    if cache:
        cached = cache.get("validation", payload)
        if cached:
            return cached["validation"]

    validation = _chat_json_with_retries(
        provider=provider,
        model=model,
        base_url=base_url,
        system=VALIDATION_SYSTEM,
        user=user,
        temperature=0.1,
        top_p=0.9,
        fallback={
            "confidence_score": 0,
            "hallucinations": ["Model returned non-JSON output; fallback applied."],
            "contradictions": [],
            "missing_facts": [],
            "uncertain_entries": ["Validation parser fallback used."],
            "validation_report": "Validation parser fallback used due to invalid model JSON output.",
        },
    )

    if cache:
        cache.set("validation", payload, {"validation": validation})
    return validation


def build_trusted_output(
    extracted: Dict[str, Any], validation: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    trusted = dict(extracted)

    evidence = extracted.get("evidence") or []
    if isinstance(evidence, list):
        trusted["evidence_count"] = len([e for e in evidence if e and e != "NOT STATED"])
    else:
        trusted["evidence_count"] = 0 if evidence in (None, "NOT STATED") else 1

    financial = extracted.get("financial_impact") or []
    if isinstance(financial, list):
        trusted["financial_items_count"] = len([f for f in financial if f and f != "NOT STATED"])
    else:
        trusted["financial_items_count"] = 0 if financial in (None, "NOT STATED") else 1

    trusted["confidence_score"] = validation.get("confidence_score", "NOT STATED")
    trusted["validation_report"] = validation.get("validation_report", "NOT STATED")
    trusted["flags"] = {
        "hallucinations": validation.get("hallucinations", []),
        "contradictions": validation.get("contradictions", []),
        "missing_facts": validation.get("missing_facts", []),
        "uncertain_entries": validation.get("uncertain_entries", []),
    }
    return trusted, validation


def _extract_chunk_ids(source_chunks: str) -> List[str]:
    if not source_chunks:
        return []
    return re.findall(r"\[(C\d{3})\]", source_chunks)


def enforce_citations(extracted: Dict[str, Any]) -> Dict[str, Any]:
    chunk_ids = extracted.get("source_chunk_ids")
    if not isinstance(chunk_ids, list):
        extracted["source_chunk_ids"] = ["NOT STATED"]
    else:
        cleaned = [str(c).strip() for c in chunk_ids if str(c).strip()]
        extracted["source_chunk_ids"] = cleaned if cleaned else ["NOT STATED"]

    field_sources = extracted.get("field_sources")
    if not isinstance(field_sources, dict):
        field_sources = {}
    normalized_field_sources: Dict[str, List[str]] = {}
    for key in EXTRACTION_SCHEMA.get("field_sources", {}).keys():
        vals = field_sources.get(key)
        if not isinstance(vals, list):
            normalized_field_sources[key] = ["NOT STATED"]
            continue
        cleaned_vals = [str(v).strip() for v in vals if str(v).strip()]
        normalized_field_sources[key] = cleaned_vals if cleaned_vals else ["NOT STATED"]
    extracted["field_sources"] = normalized_field_sources
    return extracted


def run_consistency_checks(
    extracted: Dict[str, Any],
    source_chunks: Optional[str],
) -> Dict[str, List[str]]:
    checks = {
        "hallucinations": [],
        "contradictions": [],
        "missing_facts": [],
        "uncertain_entries": [],
    }

    chunk_ids = set(_extract_chunk_ids(source_chunks or ""))
    cited_ids = set()
    for cid in extracted.get("source_chunk_ids", []):
        if isinstance(cid, str) and cid != "NOT STATED":
            cited_ids.add(cid)
    for vals in (extracted.get("field_sources") or {}).values():
        if isinstance(vals, list):
            for cid in vals:
                if isinstance(cid, str) and cid != "NOT STATED":
                    cited_ids.add(cid)

    if chunk_ids and not cited_ids:
        checks["missing_facts"].append("No source_chunk_ids were cited in extraction output.")
    unknown_citations = sorted([cid for cid in cited_ids if cid not in chunk_ids])
    if unknown_citations:
        checks["hallucinations"].append(
            "Unknown chunk citations found: " + ", ".join(unknown_citations)
        )

    source_text = (source_chunks or "").lower()
    weapon_used = extracted.get("weapon_used") or []
    has_firearm_claim = any("gun" in str(w).lower() or "firearm" in str(w).lower() for w in weapon_used)
    if has_firearm_claim and ("firearm recovery: none" in source_text or "firearm recovery none" in source_text):
        checks["uncertain_entries"].append(
            "Firearm appears in extracted weapon_used but report notes no firearm recovered."
        )

    timeline = extracted.get("timeline_of_events") or []
    times: List[Tuple[int, str]] = []
    time_re = re.compile(r"\b(\d{1,2}):(\d{2})\b")
    for item in timeline:
        text = str(item)
        m = time_re.search(text)
        if not m:
            continue
        hour = int(m.group(1))
        minute = int(m.group(2))
        total = hour * 60 + minute
        times.append((total, text))
    if len(times) >= 2:
        ordered = all(times[i][0] <= times[i + 1][0] for i in range(len(times) - 1))
        if not ordered:
            checks["contradictions"].append(
                "timeline_of_events appears out of chronological order."
            )

    suspect_names = set()
    for s in extracted.get("suspect_information") or []:
        if isinstance(s, dict):
            name = str(s.get("name") or "").strip().lower()
            if name and name != "not stated":
                suspect_names.add(name)
    witness_names = set()
    for w in extracted.get("witnesses") or []:
        if isinstance(w, dict):
            name = str(w.get("name") or "").strip().lower()
            if name and name != "not stated":
                witness_names.add(name)
    overlap = sorted(suspect_names.intersection(witness_names))
    if overlap:
        checks["contradictions"].append(
            "Same name appears as suspect and witness: " + ", ".join(overlap)
        )

    return checks


def enforce_schema(data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    def normalize(value: Any, template: Any) -> Any:
        if isinstance(template, dict):
            value = value if isinstance(value, dict) else {}
            return {k: normalize(value.get(k), v) for k, v in template.items()}
        if isinstance(template, list):
            item_template = template[0] if template else "string"
            if not isinstance(value, list):
                if value in (None, "", "NOT STATED"):
                    return ["NOT STATED"]
                return [normalize(value, item_template)]
            if len(value) == 0:
                return ["NOT STATED"]
            return [normalize(v, item_template) for v in value]
        if value in (None, "", []):
            return "NOT STATED"
        return value

    return {k: normalize(data.get(k), v) for k, v in schema.items()}
