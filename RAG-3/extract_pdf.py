"""Extract verse translations from the supplied Bhagavad Gita PDF to CSV."""
import csv
import re

from pypdf import PdfReader

PDF_PATH = "data/bhagavad-gita-as-it-is.pdf"
CSV_PATH = "data/verses.csv"


def main():
    reader = PdfReader(PDF_PATH)
    if reader.is_encrypted and not reader.decrypt(""):
        raise SystemExit("Could not open the PDF with its empty password.")
    book = "\n".join(page.extract_text() or "" for page in reader.pages)

    chapter_pattern = re.compile(r"-\s*CHAPTER\s+(\d+)\s*-", re.I)
    verse_pattern = re.compile(r"\bTEXTS?\s+(\d+(?:\s*[-–]\s*\d+)?)\b", re.I)
    markers = sorted(
        [(m.start(), "chapter", m) for m in chapter_pattern.finditer(book)]
        + [(m.start(), "verse", m) for m in verse_pattern.finditer(book)]
    )
    chapter = None
    verses = []
    for index, (start, kind, match) in enumerate(markers):
        if kind == "chapter":
            chapter = match.group(1)
            continue
        if chapter is None:
            continue
        end = markers[index + 1][0] if index + 1 < len(markers) else len(book)
        section = book[match.end():end]
        translation = re.search(r"\bTRANSLATION\b(.*?)(?=\bPURPORT\b|$)", section, re.I | re.S)
        if not translation:
            continue
        passage = re.sub(
            r"Copyright\s*©\s*1998\s*The Bhaktivedanta Book Trust Int'l\.\s*All Rights Reserved\.",
            "",
            translation.group(1),
            flags=re.I,
        )
        text = " ".join(passage.split())
        if text:
            verses.append({
                "chapter": chapter,
                "verse": re.sub(r"\s*[-–]\s*", "-", match.group(1)),
                "text": text,
                "translation": "A. C. Bhaktivedanta Swami Prabhupada, Bhagavad-gita As It Is",
                "keywords": "",
            })

    if not verses:
        raise SystemExit("No verse translations were detected. Check the PDF text and format.")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["chapter", "verse", "text", "translation", "keywords"])
        writer.writeheader()
        writer.writerows(verses)
    print(f"Extracted {len(verses)} verse translations to {CSV_PATH}. Review the CSV before indexing it.")


if __name__ == "__main__":
    main()
