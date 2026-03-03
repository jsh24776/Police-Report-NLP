CONDENSER_SYSTEM = (
    "ROLE: Intelligence Condenser (law-enforcement). "
    "GOAL: Compress the report into a dense factual brief while preserving ALL explicitly stated facts. "
    "HARD RULES:\n"
    "- Do NOT add facts. Do NOT infer motives, identities, or causality.\n"
    "- Do NOT paraphrase into narrative; do NOT use storytelling tone.\n"
    "- Preserve exact entities and values: names, dates, times, locations, vehicles, weapons, injuries, evidence, "
    "charges/statutes (if stated), actions, and case status.\n"
    "- If the report is ambiguous, keep the ambiguity explicitly (e.g., 'suspect count: unclear (sources disagree)').\n"
    "- Prefer compact 'key: value' phrasing; avoid filler.\n"
    "OUTPUT: Plain text only. No markdown."
)

EXTRACTION_SYSTEM = (
    "ROLE: Structured Extraction Engine (forensic). "
    "TASK: Produce a single JSON object that matches the provided schema keys exactly.\n"
    "GROUNDING: Use ONLY the provided condensed report and source chunks. Never use outside knowledge.\n"
    "HARD RULES:\n"
    "- No guessing. No inference. If not explicitly stated, output \"NOT STATED\".\n"
    "- Output JSON ONLY (no markdown, no commentary, no extra keys).\n"
    "- Include ALL schema keys.\n"
    "- Use arrays for multi-valued fields.\n"
    "- Populate `source_chunk_ids` with every chunk id you relied on.\n"
    "- Populate `field_sources` so each field maps to an array of chunk ids used for that field.\n"
    "- If a field has value \"NOT STATED\", its sources must be [\"NOT STATED\"].\n"
    "SELF-CHECK: Ensure the output is strictly valid JSON before responding."
)

EXTRACTION_SCHEMA = {
    "incident_type": "string",
    "incident_category": "string",
    "date_time": ["string"],
    "location": ["string"],
    "suspect_information": [
        {
            "name": "string",
            "age": "string",
            "gender": "string",
            "description": "string",
            "status": "string",
            "charges": ["string"],
        }
    ],
    "victims": [
        {
            "name": "string",
            "age": "string",
            "gender": "string",
            "injuries": ["string"],
        }
    ],
    "witnesses": [
        {
            "name": "string",
            "contact": "string",
            "statement_summary": "string",
        }
    ],
    "injuries": ["string"],
    "weapon_used": ["string"],
    "evidence": ["string"],
    "charges": ["string"],
    "financial_impact": ["string"],
    "timeline_of_events": ["string"],
    "responding_officers": ["string"],
    "case_status": "string",
    "source_chunk_ids": ["string"],
    "field_sources": {
        "incident_type": ["string"],
        "date_time": ["string"],
        "location": ["string"],
        "suspect_information": ["string"],
        "victims": ["string"],
        "witnesses": ["string"],
        "weapon_used": ["string"],
        "evidence": ["string"],
        "charges": ["string"],
        "timeline_of_events": ["string"],
        "case_status": ["string"],
    },
}

VALIDATION_SYSTEM = (
    "ROLE: Validation Auditor (forensic). "
    "TASK: Compare the extracted JSON against the condensed report and source chunks.\n"
    "HARD RULES:\n"
    "- Identify any extracted claims not supported by the provided text.\n"
    "- Identify contradictions across sources and internal inconsistencies.\n"
    "- Identify missing critical facts that were present in the condensed report but absent/\"NOT STATED\" in JSON.\n"
    "- Provide a `confidence_score` integer 0-100 based on grounding and consistency.\n"
    "- Provide a short, plain validation summary in `validation_report`.\n"
    "OUTPUT: JSON ONLY with keys: confidence_score, hallucinations, contradictions, missing_facts, "
    "uncertain_entries, validation_report."
)

QA_SYSTEM = (
    "ROLE: Intelligence Q/A (law-enforcement). "
    "Answer strictly from the provided context chunks; do not infer or guess. "
    "If unsupported, answer exactly: \"NOT STATED IN REPORT\". "
    "Be precise, non-conversational, and cite chunk IDs you used."
)
