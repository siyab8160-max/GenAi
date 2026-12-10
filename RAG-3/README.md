# Gita Reflection Chatbot

A small RAG chatbot that searches Bhagavad Gita verse translations for passages related to a user's concern, then asks Gemini to write a brief reflection grounded in those passages.

## How it works

1. The authorized book PDF is included at `data/bhagavad-gita-as-it-is.pdf`.
2. `extract_pdf.py` extracts verse translations into `data/verses.csv`.
3. `ingest.py` creates local `all-MiniLM-L6-v2` embeddings and saves verses and citations in Chroma (`chroma_db/`).
4. `rag.py` embeds a user's concern locally, retrieves the four closest verses, then sends the concern and passages to Gemini to write the response.
5. `app.py` provides a Streamlit chat interface. You can also run `python3 rag.py` for a terminal chat.

## Setup

Requires Python 3.11+ and a Gemini API key. Create a virtual environment, install dependencies, and add your key to `.env`:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
```

Build the corpus and local index from the included PDF:

```bash
python3 extract_pdf.py
python3 ingest.py
```

Run the terminal chatbot:

```bash
python3 rag.py
```

Or launch the web chat:

```bash
streamlit run app.py
```

`all-MiniLM-L6-v2` embeddings run locally. Only Gemini response generation uses the API key. If you change the verse CSV or embedding model, run `python3 ingest.py` again.

## Data and safety

The PDF is included with the user's confirmation of redistribution rights. The repository includes only `data/verses.example.csv`, an empty template; extracted verse text remains local in `data/verses.csv`. The chatbot is a reflective reading aid, not therapy or medical care. It cannot diagnose, and it should not replace trusted human support.
