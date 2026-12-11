#!/usr/bin/env python3
"""OCR-first image/PDF RAG pipeline for the Case 1 hybrid-search assignment."""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import io
import logging
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps
import pymupdf as fitz
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb


ROOT = Path(__file__).resolve().parent
SEPARATOR = "----------"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def get_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ocr_image(image: Image.Image) -> str:
    # Normalize orientation and convert to grayscale to improve OCR consistency.
    return pytesseract.image_to_string(ImageOps.grayscale(ImageOps.exif_transpose(image)), config="--psm 6")


def load_pages(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    require(files, f"No scanned PDF or image files found under {data_dir}. Add the case corpus and rerun.")
    pages, summaries = [], []
    for file in files:
        if file.suffix.lower() == ".pdf":
            doc = fitz.open(file)
            for i, page in enumerate(doc, 1):
                layer_text = page.get_text("text") or ""
                image_count = len(page.get_images(full=True))
                pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72), alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = ocr_image(img)
                pages.append({"source": file.name, "page": i, "text": text, "text_layer_chars": len(layer_text), "image_count": image_count})
                summaries.append({"source": file.name, "page": i, "text_layer_chars": len(layer_text), "image_count": image_count, "ocr_chars": len(text), "method": "OCR (Tesseract, 300 dpi)"})
        else:
            with Image.open(file) as img:
                text = ocr_image(img)
            pages.append({"source": file.name, "page": 1, "text": text, "text_layer_chars": 0, "image_count": 1})
            summaries.append({"source": file.name, "page": 1, "text_layer_chars": 0, "image_count": 1, "ocr_chars": len(text), "method": "OCR (Tesseract, source image)"})
    return pages, summaries


def clean_pages(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply the five handbook cleaning operations and count edits for each one."""
    prepared = []
    stats = Counter()
    for p in pages:
        raw = p["text"].replace("\x0c", "")
        normalized = unicodedata.normalize("NFKC", raw)
        unicode_changes = int(normalized != raw)
        normalized, hyphens = re.subn(r"(?<=\w)-\s*\n\s*(?=\w)", "", normalized)
        stats["Text Normalization"] += hyphens + unicode_changes
        lines = []
        for line in normalized.splitlines():
            compact = re.sub(r"\s+", " ", line).strip()
            if compact != line.strip():
                stats["Whitespace Removal"] += 1
            if compact:
                lines.append(compact)
        prepared.append({**p, "lines": lines})
    # Identify repeated first/last nonempty lines across pages (headers and footers).
    counts = Counter()
    for p in prepared:
        edge_lines = p["lines"][:2] + p["lines"][-2:]
        for line in set(edge_lines):
            counts[line.casefold()] += 1
    threshold = max(2, math.ceil(len(prepared) * 0.5))
    repeated = {line for line, count in counts.items() if count >= threshold and len(line) < 140}
    seen: set[str] = set()
    result = []
    for p in prepared:
        output = []
        for idx, line in enumerate(p["lines"]):
            if line.casefold() in repeated and (idx < 2 or idx >= len(p["lines"]) - 2):
                stats["Header and Footer Removal"] += 1
                continue
            if re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", line, re.I):
                stats["Page Number Removal"] += 1
                continue
            key = re.sub(r"\W+", " ", line.casefold()).strip()
            if key and key in seen:
                stats["Duplicate Text Removal"] += 1
                continue
            if key:
                seen.add(key)
            output.append(line)
        stats["Whitespace Removal"] += max(0, len(output) - 1)
        result.append({**p, "text": " ".join(output)})
    return result, dict(stats)


def semantic_chunks(pages: list[dict[str, Any]], min_chars: int, max_chars: int, model: SentenceTransformer, threshold: float) -> list[dict[str, Any]]:
    """Split semantically, enforce size bounds, and never combine separate PDF pages."""
    chunks = []
    for page in pages:
        text = page["text"].strip()
        if not text:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
        sent_vectors = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False) if sentences else []
        segments: list[str] = []
        current_sentences: list[str] = []
        current = ""
        for idx, sentence in enumerate(sentences):
            semantic_break = bool(current and len(current) >= min_chars and float(np.dot(sent_vectors[idx - 1], sent_vectors[idx])) < threshold)
            size_break = bool(current and len(current) + len(sentence) + 1 > max_chars)
            if current and (semantic_break or size_break):
                segments.append(current.strip())
                current_sentences = []
                current = sentence
            else:
                current = (current + " " + sentence).strip()
            current_sentences.append(sentence)
        if current:
            segments.append(current.strip())
        if len(segments) > 1 and len(segments[-1]) < min_chars and len(segments[-2]) + 1 + len(segments[-1]) <= max_chars:
            segments[-2] = segments[-2] + " " + segments.pop()
        for idx, text_chunk in enumerate(segments, 1):
            chunks.append({"id": f"p{page['page']}_c{idx-1:02d}", "source": page["source"], "page": page["page"], "text": text_chunk})
    return chunks


def terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b)
    return (a @ b) / np.maximum(denom, 1e-12)


def retrieve(question: str, chunks: list[dict[str, Any]], embeddings: np.ndarray, model: SentenceTransformer, bm25: BM25Okapi, top_k: int, rrf_k: int) -> list[dict[str, Any]]:
    qv = model.encode([question], normalize_embeddings=True)[0]
    dense_scores = cosine(embeddings, qv)
    dense_order = np.argsort(-dense_scores).tolist()
    sparse_scores = bm25.get_scores(terms(question))
    sparse_order = [int(i) for i in np.argsort(-sparse_scores) if sparse_scores[i] > 0]
    dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
    sparse_rank = {idx: rank + 1 for rank, idx in enumerate(sparse_order)}
    rrf_scores = {i: 1 / (rrf_k + dense_rank[i]) + (1 / (rrf_k + sparse_rank[i]) if i in sparse_rank else 0.0) for i in range(len(chunks))}
    fused = sorted(range(len(chunks)), key=lambda i: rrf_scores[i], reverse=True)
    return [{**chunks[i], "score": float(rrf_scores[i]), "dense_rank": dense_rank[i], "bm25_rank": sparse_rank.get(i, "-"), "cosine": float(dense_scores[i])} for i in fused[:top_k]]


def answer(question: str, found: list[dict[str, Any]], threshold: float) -> tuple[str, bool]:
    if not found or found[0]["cosine"] < threshold:
        return "I couldn't find this in the document.", True
    return f"{found[0]['text']}  [page {found[0]['page']}]", False


def source_label(hit: dict[str, Any]) -> str:
    return f"{hit['id']}"


def overlap_score(prediction: str, reference: str) -> float:
    a, b = set(terms(prediction)), set(terms(reference))
    return len(a & b) / len(b) if b else 0.0


def evaluate(test_rows: list[dict[str, str]], chunks: list[dict[str, Any]], embeddings: np.ndarray, model: SentenceTransformer, bm25: BM25Okapi, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows, times = [], {"Naive RAG": [], "Required": []}
    threshold, k = config["refusal_threshold"], config["top_k"]
    for item in test_rows:
        q = item["question"]
        expect_refuse = item["should_refuse"].strip().lower() in {"yes", "true", "1"}
        for pipeline in ("Naive RAG", "Required"):
            start = time.perf_counter()
            if pipeline == "Naive RAG":
                qv = model.encode([q], normalize_embeddings=True)[0]
                sims = cosine(embeddings, qv)
                order = np.argsort(-sims)[:k]
                hits = [{**chunks[i], "cosine": float(sims[i]), "score": float(sims[i])} for i in order]
            else:
                hits = retrieve(q, chunks, embeddings, model, bm25, k, config["rrf_k"])
            pred, refused = answer(q, hits, threshold)
            elapsed = time.perf_counter() - start
            times[pipeline].append(elapsed)
            if expect_refuse:
                hit, rr, correctness, faithfulness = "-", "-", "-", "-"
            else:
                expected = {part.strip() for part in item["expected_sources"].split("|") if part.strip()}
                retrieved_relevant = [(rank, h) for rank, h in enumerate(hits, 1) if h["id"] in expected or f"page:{h['page']}" in expected]
                hit = int(bool(retrieved_relevant))
                rr = 1 / retrieved_relevant[0][0] if retrieved_relevant else 0.0
                correctness = overlap_score(pred, item["reference_answer"])
                faithfulness = overlap_score(pred, " ".join(h["text"] for h in hits))
            result = {"Pipeline": pipeline, "ID": item["id"], "Hit@3": hit, "RR": rr, "Correctness": correctness, "Faithfulness": faithfulness, "Refused": "yes" if refused else "no", "Seconds": elapsed}
            rows.append(result)
    summary = {}
    for name in ("Naive RAG", "Required"):
        subset = [r for r in rows if r["Pipeline"] == name]
        answerable = [r for r in subset if r["Hit@3"] != "-"]
        out_scope = [r for r in subset if r["Hit@3"] == "-"]
        summary[name] = {m: sum(float(r[m]) for r in answerable) / max(1, len(answerable)) for m in ("Hit@3", "RR", "Correctness", "Faithfulness")}
        refused_count = sum(r["Refused"] == "yes" for r in out_scope)
        summary[name]["Refusal rate"] = f"{refused_count / len(out_scope):.2f} ({refused_count} of {len(out_scope)})" if out_scope else "0.00 (0 of 0)"
        summary[name]["Wrongly refused in-scope"] = sum(r["Refused"] == "yes" for r in answerable)
        summary[name]["Average seconds"] = sum(times[name]) / max(1, len(times[name]))
    return rows, summary, {"times": times}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    started = time.perf_counter()
    run_started = dt.datetime.now().astimezone()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = get_config(config_path)
    data_dir = (ROOT / config["data_dir"]).resolve()
    golden_path = (ROOT / config["golden_test_set"]).resolve()
    require(golden_path.exists(), f"Golden test set not found: {golden_path}")
    test_df = pd.read_csv(golden_path).fillna("")
    required_cols = {"id", "question", "reference_answer", "expected_sources", "should_refuse"}
    require(required_cols.issubset(test_df.columns), f"Golden CSV needs these columns: {', '.join(sorted(required_cols))}")
    require(len(test_df) == 8, f"Updated output format requires 8 evaluation rows (Q1-Q6 and X1-X2); found {len(test_df)}.")
    require(test_df["id"].tolist() == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "X1", "X2"], "Golden test IDs must be ordered Q1-Q6, X1-X2.")
    require(int((test_df["should_refuse"].str.lower() == "yes").sum()) == 2, "Golden test set must mark exactly X1 and X2 as out of scope.")

    pages, load_rows = load_pages(data_dir)
    clean, clean_counts = clean_pages(pages)
    # Keep model download/weight-loading progress out of the assignment transcript.
    previous_log_level = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            model = SentenceTransformer(config["embedding_model"])
    finally:
        logging.disable(previous_log_level)
    chunks = semantic_chunks(clean, int(config["min_chunk_chars"]), int(config["max_chunk_chars"]), model, float(config.get("semantic_similarity_threshold", 0.3)))
    require(chunks, "OCR produced no usable text. Verify the scans and Tesseract language/data setup.")

    print("========== STEP 0: RUN INFO ==========")
    print(f"Student / team : {config['student_team']}")
    print(f"Document       : {Path(load_rows[0]['source']).stem + '.pdf'}")
    print(f"Python version : {sys.version.split()[0]}")
    import importlib.metadata as md
    libs = ["PyMuPDF", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    print("Libraries      : " + ", ".join(f"{name.lower()}=={md.version(name)}" for name in libs))
    print(f"OCR engine     : Tesseract {pytesseract.get_tesseract_version()}")
    print(f"LLM used       : {config['llm_used']}")
    print(f"Run started    : {run_started.strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    for file in sorted({r["source"] for r in load_rows}):
        rows = [r for r in load_rows if r["source"] == file]
        print(f"File: {file}\nPages loaded: {len(rows)}\nPage | Text layer chars | Images | OCR chars | Method")
        for row in rows:
            print(f"{row['page']} | {row['text_layer_chars']} | {row['image_count']} | {row['ocr_chars']} | {row['method']}")
    print(f"Total characters: {sum(r['ocr_chars'] for r in load_rows)}")

    print("\n========== STEP 2: CLEAN ==========")
    print(f"Characters before cleaning: {sum(len(p['text']) for p in pages)}")
    print(f"Characters after cleaning : {sum(len(p['text']) for p in clean)}")
    print("Method | Count")
    for method in ("Whitespace Removal", "Header and Footer Removal", "Page Number Removal", "Duplicate Text Removal", "Text Normalization"):
        print(f"{method} | {clean_counts.get(method, 0)}")
    sample_before = pages[0]["text"][:300]
    sample_after = clean[0]["text"][:300]
    print(f"--- Sample BEFORE (page {pages[0]['page']}, first 300 characters) ---\n{sample_before}")
    print(f"--- Sample AFTER (same page, first 300 characters) ---\n{sample_after}")

    print("\n========== STEP 3: CHUNK (SEMANTIC) ==========")
    print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    print(f"Parameters: model=all-MiniLM-L6-v2, similarity_threshold={config.get('semantic_similarity_threshold', 0.3)}, min_chars={config['min_chunk_chars']}, max_chars={config['max_chunk_chars']}, never across pages")
    lengths = [len(c["text"]) for c in chunks]
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk length (characters): min {min(lengths)} | avg {sum(lengths)/len(lengths):.1f} | max {max(lengths)}")
    for c in chunks[:2]:
        print(f"--- Sample chunk {chunks.index(c)+1} ---\nid: {c['id']} | metadata: page {c['page']}\n{c['text']}")

    embed_start = time.perf_counter()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    embed_time = time.perf_counter() - embed_start
    print("\n========== STEP 4: EMBED ==========")
    print(f"Model: {config['embedding_model']} (SBERT)\nEmbedding dimension: {vectors.shape[1]}\nVectors created: {len(vectors)}\nTime taken: {embed_time:.2f} s")

    client = chromadb.PersistentClient(path=str(ROOT / config["chroma_dir"]))
    if any(existing.name == config["collection_name"] for existing in client.list_collections()):
        client.delete_collection(config["collection_name"])
    collection = client.create_collection(config["collection_name"], metadata={"hnsw:space": "cosine"})
    collection.upsert(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks], embeddings=vectors.tolist(), metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks])
    print("\n========== STEP 5: VECTOR STORE ==========")
    print(f"Store: ChromaDB\nCollection / index name: {config['collection_name']}\nVectors stored: {collection.count()}\nDistance metric: cosine")
    bm25 = BM25Okapi([terms(c["text"]) for c in chunks])

    print("\n========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    retrieval_question = config["retrieval_question"]
    retrieval_hits = retrieve(retrieval_question, chunks, vectors, model, bm25, config["top_k"], config["rrf_k"])
    print(f"Question: {retrieval_question}\nRank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for rank, hit in enumerate(retrieval_hits, 1):
        bm25_rank = f"{hit['bm25_rank']}" if hit["bm25_rank"] != "-" else "-"
        print(f"{rank:<4} | {hit['id']:<8} | {hit['page']:<4} | {hit['dense_rank']:<10} | {bm25_rank:<10} | {hit['score']:.4f}")
    print("\n========== STEP 7: ANSWERS ==========")
    for i, q in enumerate(config["demo_questions"], 1):
        found = retrieve(q, chunks, vectors, model, bm25, config["top_k"], config["rrf_k"])
        pred, refused = answer(q, found, config["refusal_threshold"])
        print(f"Q{i}: {q}\nA{i}: {pred}\nSources: " + (", ".join(source_label(h) for h in found) if not refused else "None") + f"\nRefused: {'YES' if refused else 'NO'} (top score {found[0]['cosine']:.2f}, threshold {config['refusal_threshold']})\n----------")
    out = config["out_of_scope_question"]
    out_hits = retrieve(out, chunks, vectors, model, bm25, config["top_k"], config["rrf_k"])
    out_answer, refused = answer(out, out_hits, config["refusal_threshold"])
    print(f"Q3 (out of scope): {out}\nA3: {out_answer}\nSources: " + (", ".join(source_label(h) for h in out_hits) if not refused else "None") + f"\nRefused: {'YES' if refused else 'NO'} (top score {out_hits[0]['cosine']:.2f}, threshold {config['refusal_threshold']})\n----------")

    test_rows = test_df.to_dict(orient="records")
    rows, summary, _ = evaluate(test_rows, chunks, vectors, model, bm25, config)
    pd.DataFrame(rows).to_csv(ROOT / "results.csv", index=False)
    print("\n========== STEP 8: EVALUATION (K = 3) ==========")
    for pipeline in ("Naive RAG", "Required"):
        print(f"Pipeline: {'Required (Hybrid)' if pipeline == 'Required' else pipeline}\nID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")
        for row in rows:
            if row["Pipeline"] == pipeline:
                rr = f"{row['RR']:.2f}" if isinstance(row["RR"], (int, float)) else row["RR"]
                correct = f"{row['Correctness']:.2f}" if isinstance(row["Correctness"], (int, float)) else row["Correctness"]
                faithful = f"{row['Faithfulness']:.2f}" if isinstance(row["Faithfulness"], (int, float)) else row["Faithfulness"]
                print(f"{row['ID']:<3} | {row['Hit@3']:<5} | {rr:<4} | {correct:<11} | {faithful:<12} | {row['Refused']}")
    print("\n---------- SUMMARY ----------")
    print("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for name in ("Naive RAG", "Required"):
        m = summary[name]
        label = "Required (Hybrid)" if name == "Required" else name
        print(f"{label:<18} | {m['Hit@3']:.2f}  | {m['RR']:.2f} | {m['Correctness']:.2f}        | {m['Faithfulness']:.2f}         | {m['Refusal rate']}")
    print(f"Wrongly refused in-scope questions: Naive {summary['Naive RAG']['Wrongly refused in-scope']} | Required {summary['Required']['Wrongly refused in-scope']}")
    print(f"Average time per question: Naive {summary['Naive RAG']['Average seconds']:.3f} s | Required {summary['Required']['Average seconds']:.3f} s")
    print("Saved per-question results to results.csv")
    duration = time.perf_counter() - started
    print(f"========== RUN COMPLETE: {duration:.3f} s ==========")


if __name__ == "__main__":
    main()
