"""Read one-verse-per-row CSV, embed it, and save a local Chroma index."""
import csv

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

CSV_PATH = "data/verses.csv"
DB_DIR = "chroma_db"
COLLECTION = "gita_verses"
BATCH_SIZE = 32
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    load_dotenv()
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row.get("text", "").strip()]
    required = {"chapter", "verse", "text", "translation"}
    if not rows:
        raise SystemExit(f"{CSV_PATH} is empty. Add authorized verse rows first.")
    if not required.issubset(rows[0]):
        raise SystemExit(f"CSV must include columns: {', '.join(sorted(required))}")

    model = SentenceTransformer(EMBEDDING_MODEL)
    database = chromadb.PersistentClient(path=DB_DIR)
    # Recreate it so a previous model's vector size cannot conflict.
    if COLLECTION in [item.name for item in database.list_collections()]:
        database.delete_collection(COLLECTION)
    collection = database.create_collection(COLLECTION)

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        texts = [row["text"].strip() for row in batch]
        embeddings = model.encode(texts, normalize_embeddings=True)
        collection.add(
            ids=[f"{row['chapter']}:{row['verse']}:{start+i}" for i, row in enumerate(batch)],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[{
                "chapter": row["chapter"].strip(),
                "verse": row["verse"].strip(),
                "translation": row["translation"].strip(),
                "keywords": row.get("keywords", "").strip(),
            } for row in batch],
        )
    print(f"Indexed {len(rows)} verses in {DB_DIR}/")


if __name__ == "__main__":
    main()
