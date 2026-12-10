# PDF question answering

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r req.txt`.
3. Set `GOOGLE_API_KEY` in `.env` for Gemini chat and embeddings.

## Run

Run `python ask.py` from this folder. The script loads `sample pdf/07-Diameter.pdf` and prompts for questions. Type `exit` to quit. PDF chunks are sent to Google's Gemini embedding API, and each question plus its retrieved context is sent to Gemini for an answer.

To use a different PDF, change the path passed to `load_pdf` in `ask.py`.
