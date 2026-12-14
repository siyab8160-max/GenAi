"""Small, fully local PDF RAG pipeline for the TitanCloud runbook."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Iterable

import chromadb
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "data" / "titancloud_sre_incident_runbook.pdf"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "titancloud_runbook"
EMBEDDING_DIM = 384
CHUNK_SIZE = 900
CHUNK_OVERLAP = 140
GENERATION_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

STOP_WORDS = {
    "a", "an", "and", "are", "at", "be", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "the", "to", "what", "when", "which",
    "who", "with", "does", "do", "if", "will", "was", "were", "across",
}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def _embedding(text: str) -> list[float]:
    """Create a deterministic signed feature-hashing embedding without a model download."""
    words = _tokens(text)
    features = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    vector = [0.0] * EMBEDDING_DIM
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        vector[value % EMBEDDING_DIM] += 1.0 if (value >> 8) & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _chunks(text: str) -> Iterable[str]:
    text = re.sub(r"\s+", " ", text).strip()
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)


def _client():
    DB_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DB_PATH))


def build_index() -> int:
    """Extract PDF pages, chunk them, embed locally, and persist them in ChromaDB."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Assigned PDF not found: {PDF_PATH}")
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine", "embedding": "local-feature-hashing-v1"}
    )
    ids, docs, metas, vectors = [], [], [], []
    for page_num, page in enumerate(PdfReader(str(PDF_PATH)).pages, start=1):
        text = page.extract_text() or ""
        for chunk_num, chunk in enumerate(_chunks(text), start=1):
            ids.append(f"p{page_num}-c{chunk_num}")
            docs.append(chunk)
            metas.append({"page": page_num, "chunk_id": ids[-1]})
            vectors.append(_embedding(chunk))
    for offset in range(0, len(ids), 100):
        collection.add(
            ids=ids[offset:offset + 100], documents=docs[offset:offset + 100],
            metadatas=metas[offset:offset + 100], embeddings=vectors[offset:offset + 100],
        )
    return len(ids)


def _collection():
    client = _client()
    try:
        collection = client.get_collection(COLLECTION)
    except Exception:
        build_index()
        collection = client.get_collection(COLLECTION)
    return collection


def ensure_index() -> tuple[int, bool]:
    """Reuse a persisted collection, rebuilding only when none is available."""
    client = _client()
    try:
        collection = client.get_collection(COLLECTION)
        count = collection.count()
        if count:
            return count, False
    except Exception:
        pass
    return build_index(), True


def _load_env_file() -> None:
    """Load simple KEY=VALUE entries from the project .env without overwriting env."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _generate_grounded_answer(question: str, contexts: list[str]) -> str:
    _load_env_file()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in the environment or project .env before calling answer().")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    evidence = "\n\n".join(contexts)
    prompt = (
        "Use only the supplied PDF excerpt. If it does not support the answer, "
        "output exactly [not found]. Otherwise copy the shortest supporting "
        "sentence or bullet text verbatim. For questions needing multiple facts, "
        "copy each supporting span exactly and put the spans on separate lines. "
        "Do not paraphrase, add words, labels, quotation marks, or citations. "
        "If the facts are present, do not abstain.\n\n"
        f"PDF EXCERPT:\n{evidence}\n\nQUESTION: {question}"
    )
    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", GENERATION_MODEL),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0),
            )
            break
        except Exception as exc:
            is_temporary = "503" in str(exc) or getattr(exc, "code", None) == 503
            if not is_temporary or attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    generated = (response.text or "").strip()
    if generated == "[not found]":
        return generated
    # Accept only verbatim text from the retrieved evidence. This provides a
    # deterministic grounding gate even if the model ignores the instruction.
    normalize = lambda value: re.sub(r"\s+", " ", value).strip().casefold()
    source = normalize(evidence)
    spans = [line.strip().lstrip("-• ").strip() for line in generated.splitlines() if line.strip()]
    if not spans:
        spans = [generated]
    if not all(normalize(span) and normalize(span) in source for span in spans):
        return "[not found]"
    return " ".join(spans)


def _grounded_excerpt(question: str, context: str) -> str:
    """Return only verbatim lines from a retrieved chunk that overlap the question."""
    q_tokens = set(_tokens(question))
    # PDF extraction may flatten line breaks; split into short source sentences.
    lines = [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9-])|\s+[-•]\s+", context) if part.strip()]
    scored = []
    for line in lines:
        line_tokens = set(_tokens(line))
        overlap = q_tokens & line_tokens
        if overlap:
            scored.append((len(overlap), line))
    if not scored:
        return ""
    # Require more than incidental overlap when possible, then retain the best
    # source sentences. This keeps excerpts focused and strictly extractive.
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [line for score, line in scored if score >= 2][:3]
    if not selected:
        selected = [scored[0][1]]
    return " ".join(dict.fromkeys(selected))


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}.

    Gemini generates a concise extractive answer from retrieved PDF text. If
    ChromaDB has no sufficiently relevant evidence, the exact abstention returns.
    """
    if not question or not question.strip():
        return {"answer": "[not found]", "sources": []}
    collection = _collection()
    result = collection.query(
        query_embeddings=[_embedding(question)], n_results=min(5, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    if not docs or not distances or distances[0] > 0.84:
        return {"answer": "[not found]", "sources": []}
    # Retrieve top evidence and pass only those PDF chunks to Gemini.
    candidates = []
    for doc, meta, distance in zip(docs, metas, distances):
        if distance > 0.88:
            continue
        candidates.append((distance, doc, meta))
    if not candidates:
        return {"answer": "[not found]", "sources": []}
    candidates.sort(key=lambda item: item[0])
    best_dist = candidates[0][0]
    chosen = [item for item in candidates if item[0] <= best_dist + 0.10][:2]
    sources = list(dict.fromkeys(f"page {item[2]['page']} ({item[2]['chunk_id']})" for item in chosen))
    contexts = list(dict.fromkeys(item[1] for item in chosen))
    try:
        generated = _generate_grounded_answer(question, contexts)
    except Exception as exc:
        # Gemini quotas and transient service errors should not prevent answers
        # when the retrieved PDF already contains an exact supporting excerpt.
        excerpts = [excerpt for context in contexts if (excerpt := _grounded_excerpt(question, context))]
        if not excerpts:
            raise
        logging.warning(
            "Gemini unavailable (%s); returning an extractive answer from retrieved PDF text.",
            type(exc).__name__,
        )
        generated = " ".join(dict.fromkeys(excerpts)) if excerpts else "[not found]"
    if generated == "[not found]":
        return {"answer": generated, "sources": []}
    return {"answer": generated, "sources": sources}


def main() -> None:
    """Interactive question loop for direct use with ``python rag.py``."""
    print("TitanCloud Runbook RAG. Enter a question, or press Enter / type 'q' to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not question or question.casefold() in {"q", "quit", "exit"}:
            print("Goodbye.")
            return
        try:
            result = answer(question)
            print(f"Answer: {result['answer']}")
            if result["sources"]:
                print(f"Sources: {', '.join(result['sources'])}")
        except Exception as exc:
            print(f"Could not answer this question: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
