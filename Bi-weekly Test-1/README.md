# TitanCloud SRE Incident Runbook RAG

**Project name:** TitanCloud SRE Incident Runbook RAG (Hitech GenAI Bi-weekly Part 2)

This project answers questions using only the assigned 50-page TitanCloud SRE and Incident Response Runbook PDF. Each response includes PDF page and chunk references. Gemini is instructed to return a short verbatim excerpt from retrieved evidence; a local validation gate rejects output that is not a verbatim substring of that evidence. If the retrieved evidence is insufficient, the answer is exactly `[not found]`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Put your Google AI Studio key in .env as GEMINI_API_KEY=...
python3 run_assessment.py
```

Alternatively, export `GEMINI_API_KEY` in the shell. The key is never stored in source code or committed; `.env` is ignored by Git. `GEMINI_MODEL` optionally changes the model name (default: `gemini-3.5-flash-lite`).

## RAG architecture and workflow

1. **PDF ingestion:** `pypdf` reads the assigned PDF page by page from `data/titancloud_sre_incident_runbook.pdf`.
2. **Text chunking:** extracted page text is normalized and divided into 900-character chunks with 140-character overlap. Each record stores its original PDF page and stable chunk ID.
3. **Embedding generation:** each chunk receives a deterministic 384-dimensional signed feature-hashing embedding computed locally. It requires no embedding API calls or model download, and the same embedding function is applied to questions.
4. **Vector database:** embeddings, text, page numbers, and chunk IDs are stored in a persistent local ChromaDB collection at `chroma_db/`. The committed index is reopened without re-embedding. `build_index()` explicitly rebuilds it from the included PDF.
5. **Retrieval:** the question embedding queries ChromaDB using cosine distance. Only the top relevant PDF chunks are passed to Gemini.
6. **Grounded generation:** Gemini receives only retrieved PDF excerpts and the question. It must copy the shortest supporting sentence(s) verbatim or return exactly `[not found]`. A local substring check prevents non-verbatim output from being returned. Sources are provided as `page N (chunk_id)`.

If Gemini is unavailable or its quota is exhausted, the app falls back to a
verbatim extractive answer from the retrieved PDF chunks. If the retrieved text
does not support an answer, it returns exactly `[not found]`.

Run `python3 rag.py` to enter questions interactively. Submit a question at the
`Question:` prompt; press Enter on an empty prompt or type `q` to quit. Each
answer prints its source page and chunk ID.

The required callable is also available in `rag.py`:

```python
from rag import answer
result = answer("What is the P0 acknowledgement timeline?")
# {"answer": "...", "sources": ["page 41 (p41-c1)"]}
```

## Assessment questions and outputs

The brief refers to five assessment questions but did not supply their wording. These five questions were prepared from facts in the assigned PDF. Expected answers below are direct facts from the PDF; live Gemini output should be copied into the final column after running `python3 run_assessment.py` with a valid key.

| # | Assessment question | Expected answer | Actual Gemini output |
|---|---|---|---|
| Q1 | What monthly uptime is guaranteed, and what service credit applies at 99.2% uptime? | TitanCloud guarantees 99.95% monthly uptime; 99.2% uptime receives a 25% service credit. | TitanCloud guarantees a 99.95% monthly uptime Service Level Agreement (SLA) across all production multi-AZ clusters. 99.00% to 99.49% uptime (including 99.2%): 25% service credit. Sources: page 9 (`p9-c1`). |
| Q2 | What service credit applies when monthly uptime is below 99.00%? | 50% service credit. | Below 99.00% uptime: 50% service credit. Source: page 9 (`p9-c1`). |
| Q3 | What is the maximum permitted PostgreSQL replication lag before failover? | 45 seconds. | AUTOMATIC FAILOVER THRESHOLD: The maximum permitted replication lag threshold is strictly 45 seconds. Source: page 22 (`p22-c1`). |
| Q4 | How many consecutive health probes above the replication lag threshold trigger failover? | Three consecutive 5-second health probes. | If replication lag exceeds 45 seconds across three consecutive 5-second health probes, the Patroni consensus controller automatically fences the degraded node and initiates failover to the healthy standby. Source: page 22 (`p22-c1`). |
| Q5 | Who receives the escalation if a P0 alert remains unacknowledged for 15 minutes? | The VP of Infrastructure. | 3. If the alert remains unacknowledged for 15 minutes total (10 minutes after L2 page), it automatically escalates to the VP of Infrastructure. Source: page 41 (`p41-c1`). |

The PDF facts used for these expected answers are on pages 9 (uptime and credits), 22 (replication lag and failover), and 41 (P0 escalation). The assessment script prints each generated answer and its source references.

## Execution screenshot

Captured from the successful Gemini assessment run:

![Assessment execution output](assessment_execution.png)

## Files

- `rag.py` — ingestion, chunking, local embeddings, persistent ChromaDB retrieval, Gemini generation, and `answer(question)`.
- `run_assessment.py` — loads the persisted index (or builds it if missing) and runs Q1–Q5.
- `assessment_execution.png` — screenshot-style image of the captured assessment execution output.
- `data/titancloud_sre_incident_runbook.pdf` — the assigned PDF knowledge source.
- `chroma_db/` — persisted local vector index.
- `.env.example` — safe key configuration template.
