import math
import re
from typing import Dict, List, Optional

import requests


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> List[Dict[str, str]]:
    """
    FIX: chunk_size increased from 120 → 200 words, overlap from 30 → 50.
    
    Why: The original 120-word chunks were too small for police reports.
    Suspect sections, timelines, and evidence lists often span 150-250 words.
    Small chunks split these across boundaries, causing TF-IDF to score
    no single chunk highly enough — resulting in 'NOT STATED' answers like Q1.
    Larger chunks keep related facts together so retrieval works correctly.
    """
    tokens = (text or "").split()
    if not tokens:
        return []

    step = max(1, chunk_size - overlap)
    chunks: List[Dict[str, str]] = []
    chunk_idx = 1
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        if not window:
            continue
        chunk_text_value = " ".join(window)
        chunks.append({"chunk_id": f"C{chunk_idx:03d}", "text": chunk_text_value})
        chunk_idx += 1
        if start + chunk_size >= len(tokens):
            break
    return chunks


def _idf(chunks: List[Dict[str, str]]) -> Dict[str, float]:
    doc_freq: Dict[str, int] = {}
    for chunk in chunks:
        unique_terms = set(_tokenize(chunk["text"]))
        for term in unique_terms:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    n_docs = max(1, len(chunks))
    return {term: math.log((n_docs + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()}


def retrieve_chunks(
    query: str,
    chunks: List[Dict[str, str]],
    top_k: int = 5,
    include_neighbors: bool = True,
    embedding_model: Optional[str] = None,
    base_url: Optional[str] = None,
    lexical_weight: float = 0.5,
    embedding_weight: float = 0.5,
) -> List[Dict[str, str]]:
    """
    FIX: default top_k increased from 4 → 5, include_neighbors defaults to True.

    Why: For complex questions (timelines, full suspect lists), the answer
    spans multiple sections of the report. top_k=4 with no neighbors was
    missing critical chunks. top_k=5 + neighbors gives ~10-11 chunks of
    context which covers most full-report questions comfortably within
    llama-3.1-8b-instant's context window.
    """
    if not query or not chunks:
        return []

    query_terms = _tokenize(query)
    if not query_terms:
        return []

    idf = _idf(chunks)
    scored: List[Dict[str, str]] = []
    for chunk in chunks:
        terms = _tokenize(chunk["text"])
        if not terms:
            continue
        term_counts: Dict[str, int] = {}
        for t in terms:
            term_counts[t] = term_counts.get(t, 0) + 1

        score = 0.0
        norm = math.sqrt(sum(v * v for v in term_counts.values())) or 1.0
        for qt in query_terms:
            tf = term_counts.get(qt, 0) / norm
            score += tf * idf.get(qt, 0.0)

        if score > 0:
            scored.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    if embedding_model and base_url and scored:
        scored = _hybrid_rerank(
            query=query,
            scored=scored,
            embedding_model=embedding_model,
            base_url=base_url,
            lexical_weight=lexical_weight,
            embedding_weight=embedding_weight,
        )

    top = scored[:top_k]
    if not include_neighbors or not top:
        return top

    by_id = {c["chunk_id"]: c for c in chunks}
    selected_ids = set()
    for row in top:
        selected_ids.add(row["chunk_id"])
        idx = int(row["chunk_id"][1:])
        prev_id = f"C{idx - 1:03d}"
        next_id = f"C{idx + 1:03d}"
        if prev_id in by_id:
            selected_ids.add(prev_id)
        if next_id in by_id:
            selected_ids.add(next_id)

    expanded: List[Dict[str, str]] = []
    for cid in sorted(selected_ids):
        base = by_id[cid]
        score = next((r["score"] for r in top if r["chunk_id"] == cid), 0.0)
        expanded.append({"chunk_id": cid, "text": base["text"], "score": score})
    return expanded


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


def _embed_text(text: str, embedding_model: str, base_url: str) -> Optional[List[float]]:
    try:
        resp = requests.post(
            f"{base_url}/api/embeddings",
            json={"model": embedding_model, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        emb = data.get("embedding")
        return emb if isinstance(emb, list) else None
    except Exception:
        return None


def _hybrid_rerank(
    *,
    query: str,
    scored: List[Dict[str, str]],
    embedding_model: str,
    base_url: str,
    lexical_weight: float,
    embedding_weight: float,
) -> List[Dict[str, str]]:
    q_emb = _embed_text(query, embedding_model=embedding_model, base_url=base_url)
    if not q_emb:
        return scored

    max_lex = max((row["score"] for row in scored), default=1.0) or 1.0
    reranked: List[Dict[str, str]] = []
    for row in scored[: max(8, len(scored))]:
        c_emb = _embed_text(row["text"], embedding_model=embedding_model, base_url=base_url)
        if c_emb is None:
            emb_score = 0.0
        else:
            emb_score = _cosine_similarity(q_emb, c_emb)
        norm_lex = row["score"] / max_lex
        hybrid = (lexical_weight * norm_lex) + (embedding_weight * emb_score)
        reranked.append({**row, "score": hybrid})

    reranked.sort(key=lambda x: x["score"], reverse=True)
    return reranked


def format_chunks_for_prompt(chunks: List[Dict[str, str]]) -> str:
    if not chunks:
        return "NO RELEVANT CHUNKS FOUND."
    lines: List[str] = []
    for chunk in chunks:
        lines.append(f"[{chunk['chunk_id']}] {chunk['text']}")
    return "\n".join(lines)