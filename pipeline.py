import argparse
import json
import os
from datetime import datetime
from typing import Dict, Iterable, List

from retriever import chunk_text, format_chunks_for_prompt, retrieve_chunks
from model_client import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    ProviderName,
)
from stages import (
    Cache,
    build_trusted_output,
    extract_structured_data,
    run_consistency_checks,
    summarize_report,
    validate_extraction,
)

DEFAULT_PROVIDER = "groq" if os.getenv("GROQ_API_KEY") else "ollama"
DEFAULT_MODEL = DEFAULT_GROQ_MODEL if DEFAULT_PROVIDER == "groq" else DEFAULT_OLLAMA_MODEL
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1" if DEFAULT_PROVIDER == "groq" else DEFAULT_OLLAMA_BASE_URL


def run_pipeline(
    text: str,
    *,
    provider: ProviderName,
    model: str,
    base_url: str,
    use_cache: bool = True,
    embedding_model: str = "",
    embedding_base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> Dict:
    cache = Cache() if use_cache else None

    all_chunks = chunk_text(text)
    condensed = summarize_report(text, provider=provider, model=model, base_url=base_url, cache=cache)
    
    # Retrieve once with top_k=8 and reuse for both extraction and validation
    all_retrieved = retrieve_chunks(
        query=condensed,
        chunks=all_chunks,
        top_k=8,
        include_neighbors=True,
        embedding_model=embedding_model or None,
        base_url=embedding_base_url if embedding_model else None,
    )
    retrieved_for_extraction = all_retrieved
    retrieved_for_validation = all_retrieved[:6]  # Reuse top 6 for validation
    
    extraction_chunks = format_chunks_for_prompt(retrieved_for_extraction)
    extracted = extract_structured_data(
        condensed,
        provider=provider,
        model=model,
        base_url=base_url,
        cache=cache,
        source_chunks=extraction_chunks,
    )
    source_chunks = format_chunks_for_prompt(retrieved_for_validation)
    validation = validate_extraction(
        condensed,
        extracted,
        provider=provider,
        model=model,
        base_url=base_url,
        cache=cache,
        source_chunks=source_chunks,
    )
    rule_checks = run_consistency_checks(extracted=extracted, source_chunks=source_chunks)
    for key in ("hallucinations", "contradictions", "missing_facts", "uncertain_entries"):
        existing = validation.get(key) if isinstance(validation.get(key), list) else []
        validation[key] = existing + [x for x in rule_checks[key] if x not in existing]
    trusted, validation = build_trusted_output(extracted, validation)

    return {
        "condensed_summary": condensed,
        "extracted": extracted,
        "validation": validation,
        "trusted_output": trusted,
        "_rag": {
            "chunk_count": len(all_chunks),
            "retrieved_for_extraction": retrieved_for_extraction,
            "retrieved_for_validation": retrieved_for_validation,
        },
        "_meta": {
            "provider": provider,
            "model": model,
            "embedding_model": embedding_model or "lexical_only",
            "base_url": base_url,
            "embedding_base_url": embedding_base_url if embedding_model else "NOT USED",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
    }


def load_reports(path: str) -> Iterable[str]:
    def read_with_fallback(file_path: str) -> str:
        with open(file_path, "rb") as f:
            raw = f.read()
        for encoding in ("utf-8", "cp1252", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    if os.path.isdir(path):
        for name in os.listdir(path):
            if name.lower().endswith(".txt"):
                yield read_with_fallback(os.path.join(path, name))
    else:
        yield read_with_fallback(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Police report intelligence pipeline (Groq primary, Ollama fallback)")
    parser.add_argument("--input", required=True, help="Path to report .txt or directory")
    parser.add_argument("--output", required=True, help="Path to output .jsonl")
    parser.add_argument("--provider", choices=["groq", "ollama"], default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Inference model name for selected provider")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Inference base URL (advanced)")
    parser.add_argument("--embedding-model", default="", help="Optional Ollama embedding model (local)")
    parser.add_argument(
        "--embedding-base-url",
        default=DEFAULT_OLLAMA_BASE_URL,
        help="Ollama base URL used only for embeddings (if embedding-model is set)",
    )
    args = parser.parse_args()

    results: List[Dict] = []
    for text in load_reports(args.input):
        result = run_pipeline(
            text,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            use_cache=True,
            embedding_model=args.embedding_model,
            embedding_base_url=args.embedding_base_url,
        )
        results.append(result)

    with open(args.output, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
