import json
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

from rag.config import DOCS_DIR, EMBED_MODEL, INDEX_DIR
from rag.ingest import chunk_pages, load_pdfs


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    """Load and cache the FastEmbed model once per process."""
    return TextEmbedding(model_name=EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a float32 numpy array of L2-normalised vectors."""
    model = get_embedding_model()
    vectors = np.asarray(list(model.embed(texts)), dtype=np.float32)
    # Normalise vectors to unit length so that inner product (IndexFlatIP) equals cosine similarity.
    faiss.normalize_L2(vectors)
    return vectors


def build_index(
    docs_dir: str | Path = DOCS_DIR,
    index_dir: str | Path = INDEX_DIR,
) -> tuple[int, int]:
    """Ingest PDFs, build a FAISS IndexFlatIP index, and save index + chunks.json."""
    pages = load_pdfs(docs_dir)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No extractable text found in PDFs under '{docs_dir}'.")

    vectors = embed([chunk["text"] for chunk in chunks])
    num_chunks, dim = vectors.shape

    # IndexFlatIP computes exact inner product; with L2-normalised vectors this is cosine similarity.
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return num_chunks, dim


if __name__ == "__main__":
    start = time.perf_counter()
    n_chunks, dimension = build_index()
    elapsed = time.perf_counter() - start
    print(f"Indexed {n_chunks} chunks, dimension {dimension}, in {elapsed:.2f}s")
