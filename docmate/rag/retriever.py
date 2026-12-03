import argparse
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.config import INDEX_DIR, TOP_K
from rag.indexer import embed


def tokenize(text: str) -> list[str]:
    """Lowercase and extract word tokens."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Combines FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion."""

    def __init__(
        self,
        index_path: str | Path = Path(INDEX_DIR) / "faiss.index",
        chunks_path: str | Path = Path(INDEX_DIR) / "chunks.json",
    ) -> None:
        self.index = faiss.read_index(str(index_path))
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def vector_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Embed the query and return top k (chunk_id, cosine_similarity) pairs."""
        query_vec = np.asarray(embed([query]), dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        scores, indices = self.index.search(query_vec, k)
        return [
            (int(idx), float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx != -1
        ]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return top k (chunk_id, bm25_score) pairs."""
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        """Combine vector and keyword candidates with Reciprocal Rank Fusion."""
        n_candidates = 3 * k
        vec_results = self.vector_search(query, n_candidates)
        kw_results = self.keyword_search(query, n_candidates)

        rrf_scores: dict[int, float] = {}
        vec_sims: dict[int, float] = {idx: sim for idx, sim in vec_results}

        for rank, (idx, _) in enumerate(vec_results, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

        for rank, (idx, _) in enumerate(kw_results, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

        ranked_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:k]

        results = []
        for idx in ranked_ids:
            chunk = self.chunks[idx]
            results.append(
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "rrf_score": rrf_scores[idx],
                    "similarity": vec_sims.get(idx, 0.0),
                }
            )
        return results


def _print_chunk_line(rank: int, chunk: dict, score_label: str, score: float) -> None:
    snippet = chunk["text"].replace("\n", " ")[:80]
    print(f"  {rank}. [{chunk['source']} p.{chunk['page']}] {score_label}={score:.4f} | {snippet}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid vector + BM25 retriever")
    parser.add_argument("question", help="Query string to search for")
    parser.add_argument("--compare", action="store_true", help="Also print vector-only and keyword-only top 3")
    args = parser.parse_args()

    retriever = HybridRetriever()

    print(f"Hybrid results for: {args.question!r}")
    for rank, item in enumerate(retriever.search(args.question), start=1):
        _print_chunk_line(rank, item, "sim", item["similarity"])

    if args.compare:
        print("\nVector-only top 3:")
        for rank, (idx, sim) in enumerate(retriever.vector_search(args.question, 3), start=1):
            _print_chunk_line(rank, retriever.chunks[idx], "sim", sim)

        print("\nKeyword-only top 3:")
        for rank, (idx, score) in enumerate(retriever.keyword_search(args.question, 3), start=1):
            _print_chunk_line(rank, retriever.chunks[idx], "bm25", score)


if __name__ == "__main__":
    main()
