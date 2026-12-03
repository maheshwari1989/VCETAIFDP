import re
from pathlib import Path

import pymupdf

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR


def load_pdfs(folder: str | Path) -> list[dict]:
    """Read every .pdf in folder with PyMuPDF and return non-empty page dicts."""
    folder_path = Path(folder)
    if not folder_path.exists():
        return []

    pages: list[dict] = []
    for pdf_path in sorted(folder_path.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        pdf_has_text = False

        # Extract text page by page (1-based page numbers)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if not text.strip():
                continue
            pdf_has_text = True
            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_num,
                    "text": text,
                }
            )

        if not pdf_has_text:
            print(f"Warning: '{pdf_path.name}' has no extractable text (may be a scanned PDF).")

    return pages


def chunk_pages(
    pages: list[dict],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Clean whitespace and split each page into overlapping sentence-aligned chunks."""
    chunks: list[dict] = []
    chunk_id = 0

    for page in pages:
        # Collapse runs of whitespace into single spaces
        clean_text = re.sub(r"\s+", " ", page["text"]).strip()
        if not clean_text:
            continue

        start = 0
        text_len = len(clean_text)

        while start < text_len:
            end = min(start + size, text_len)

            # Prefer cutting right after a full stop if we are not at the end of the page
            if end < text_len:
                dot_pos = clean_text.rfind(".", start, end)
                if dot_pos > start:
                    end = dot_pos + 1

            chunk_text = clean_text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "id": chunk_id,
                        "source": page["source"],
                        "page": page["page"],
                        "text": chunk_text,
                    }
                )
                chunk_id += 1

            if end >= text_len:
                break

            # Advance with overlap, ensuring forward progress
            next_start = max(end - overlap, start + 1)
            start = next_start

    return chunks


if __name__ == "__main__":
    loaded_pages = load_pdfs(DOCS_DIR)
    all_chunks = chunk_pages(loaded_pages)
    print(f"{len(loaded_pages)} pages -> {len(all_chunks)} chunks")
    if all_chunks:
        print("First chunk:", all_chunks[0])
