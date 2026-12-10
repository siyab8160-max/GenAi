"""Small retrieval and answer layer for the Gita reflection chatbot."""
import os

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION = "gita_verses"
TOP_K = 4
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_local_embedder = None


def _embedder():
    global _local_embedder
    if _local_embedder is None:
        _local_embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _local_embedder


def _clients():
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"]), chromadb.PersistentClient(path=DB_DIR)


def answer_concern(concern: str) -> tuple[str, list[dict]]:
    """Retrieve relevant verse records and return a grounded reflection + sources."""
    concern = concern.strip()
    if not concern:
        return "Please share what has been on your mind.", []

    client, database = _clients()
    try:
        verses = database.get_collection(COLLECTION)
    except Exception as exc:
        raise RuntimeError("No verse index found. Add corpus rows and run `python ingest.py` first.") from exc

    query_vector = _embedder().encode(concern, normalize_embeddings=True).tolist()
    found = verses.query(query_embeddings=[query_vector], n_results=TOP_K)
    docs = found["documents"][0]
    metas = found["metadatas"][0]
    sources = [{"text": text, **meta} for text, meta in zip(docs, metas)]
    if not sources:
        return "I couldn't find a relevant passage in the loaded corpus. Try rephrasing, or consult the text directly.", []

    passages = "\n\n".join(
        f"[{s['chapter']}:{s['verse']}, {s['translation']}] {s['text']}"
        for s in sources
    )
    prompt = (
        "You are a compassionate Bhagavad Gita reflection companion, not a therapist or religious authority. "
        "Acknowledge the person's feeling without judging it. Use only the supplied passages; never invent, "
        "alter, or quote scripture beyond them. Offer one practical, gentle reflection and a small next step. "
        "Cite relevant chapter:verse and translation. Make clear this is one possible reflection, not a command. "
        "Keep the answer concise. If the message suggests imminent self-harm or danger, prioritize immediate "
        "safety: encourage contacting local emergency services and a trusted person now; ask if they are in "
        "immediate danger. Do not imply a verse alone is sufficient help.\n\n"
        f"Concern: {concern}\n\nRetrieved passages:\n{passages}"
    )
    response = client.models.generate_content(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return response.text or "I couldn't form a response. Please try again.", sources


def main():
    """Run a small terminal chat loop: python3 rag.py"""
    load_dotenv()
    print("Gita Reflection CLI. Type 'exit' to stop.")
    while True:
        try:
            concern = input("\nWhat has been troubling you? ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if concern.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not concern:
            continue
        try:
            response, sources = answer_concern(concern)
            print(f"\n{response}")
            if sources:
                print("\nPassages considered:")
                for source in sources:
                    print(f"- {source['chapter']}:{source['verse']} ({source['translation']})")
                    print(f"  {source['text']}")
        except Exception as exc:
            print(f"\nI couldn't respond just now: {exc}")


if __name__ == "__main__":
    main()
