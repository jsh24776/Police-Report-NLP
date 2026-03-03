import argparse
import json
from typing import Dict, List, Tuple

from json_utils import extract_json
from model_client import chat
from prompts import QA_SYSTEM
from retriever import chunk_text, format_chunks_for_prompt, retrieve_chunks


QUESTIONS = [
    "Who are all identified persons in the report (victim, witnesses, officers, vehicle occupants), and what exact role did each one have?",
    "What is the precise event timeline from first dispatch to final case status, including conflicting times and what source each time came from?",
    "What evidence supports the robbery charges versus what remains uncertain or unconfirmed (for example firearm use, number of suspects, and hit-and-run linkage)?",
    "Which witness statements contradict each other, and what are the contradictions about suspect count, weapons, and sequence of events?",
    "Based only on the report, what charges are preliminarily supported for each detained person (Reed, Turner, Price), and what key facts are still needed before final filing?",
]

EXPECTED_TERMS = {
    1: ["priya nair", "daniel brooks", "k.t.", "moreno", "kline", "patel", "tasha reed", "malik turner", "jonah price"],
    2: ["23:41", "23:43", "23:47", "23:55", "00:09", "00:22", "00:28", "00:46", "01:21", "03:10"],
    3: ["surveillance", "knife", "cash", "lottery", "cigarette", "firearm", "uncertain", "hit-and-run"],
    4: ["brooks", "k.t.", "nair", "one suspect", "two", "contradict"],
    5: ["reed", "turner", "price", "armed robbery", "aggravated assault", "conspiracy", "pending", "firearm"],
}


def load_text(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def ask_structured_question(
    *,
    question: str,
    report_chunks: List[Dict[str, str]],
    provider: str,
    model: str,
    base_url: str,
    embedding_model: str,
    embedding_base_url: str,
) -> Dict:
    retrieved = retrieve_chunks(
        question,
        report_chunks,
        top_k=5,
        include_neighbors=True,
        embedding_model=embedding_model or None,
        base_url=embedding_base_url if embedding_model else None,
    )
    context = format_chunks_for_prompt(retrieved)
    raw = chat(
        provider=provider,
        model=model,
        base_url=base_url,
        messages=[
            {
                "role": "system",
                "content": (
                    f"{QA_SYSTEM} "
                    "Return JSON only with keys: answer, evidence_chunk_ids, uncertainties, confidence_0_100."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Retrieved chunks:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "Rules:\n"
                    "- evidence_chunk_ids must be an array of chunk ids.\n"
                    "- If unsupported, answer exactly: NOT STATED IN REPORT.\n"
                ),
            },
        ],
        temperature=0.0,
        top_p=0.9,
        json_mode=True,
    )
    try:
        payload = extract_json(raw)
    except ValueError:
        payload = {
            "answer": "NOT STATED IN REPORT.",
            "evidence_chunk_ids": [],
            "uncertainties": ["Invalid JSON response"],
            "confidence_0_100": 0,
        }
    payload["_retrieved"] = retrieved
    return payload


def score_answer(question_idx: int, payload: Dict) -> Tuple[int, Dict]:
    answer = str(payload.get("answer", "")).lower()
    chunk_ids = payload.get("evidence_chunk_ids", [])
    if not isinstance(chunk_ids, list):
        chunk_ids = []

    term_hits = sum(1 for t in EXPECTED_TERMS[question_idx] if t in answer)
    term_total = len(EXPECTED_TERMS[question_idx])
    coverage = int((term_hits / max(1, term_total)) * 60)
    citation_score = 25 if len(chunk_ids) >= 2 else (10 if len(chunk_ids) == 1 else 0)
    uncertainty_score = 15 if isinstance(payload.get("uncertainties"), list) else 0
    total = min(100, coverage + citation_score + uncertainty_score)
    details = {
        "term_hits": term_hits,
        "term_total": term_total,
        "citation_count": len(chunk_ids),
    }
    return total, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Q/A quality on police report")
    parser.add_argument("--input", required=True, help="Path to report txt")
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq")
    parser.add_argument("--model", default="llama-3.1-8b-instant")
    parser.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--embedding-base-url", default="http://localhost:11434")
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    report = load_text(args.input)
    chunks = chunk_text(report)

    rows: List[Dict] = []
    for i, q in enumerate(QUESTIONS, start=1):
        payload = ask_structured_question(
            question=q,
            report_chunks=chunks,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            embedding_model=args.embedding_model,
            embedding_base_url=args.embedding_base_url,
        )
        score, details = score_answer(i, payload)
        rows.append(
            {
                "question_number": i,
                "question": q,
                "score": score,
                "score_details": details,
                "response": payload,
            }
        )

    overall = int(sum(r["score"] for r in rows) / max(1, len(rows)))
    output = {"overall_score": overall, "results": rows}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Overall score: {overall}/100")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
