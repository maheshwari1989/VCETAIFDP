# DocMate — Implementation Plan

DocMate is a local RAG (Retrieval-Augmented Generation) web app where students upload course PDFs and ask questions, receiving answers grounded strictly in those PDFs with file name and page number citations.

## Technical Stack
- **Environment:** Python 3.13 in `.venv`
- **PDF Parsing:** PyMuPDF (`pymupdf`)
- **Chunking:** Custom sentence-aware chunker (~800 chars, 120-char overlap)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Store:** FAISS (`faiss-cpu`) `IndexFlatIP` with L2-normalized vectors in `index/`
- **Keyword Search:** `rank-bm25` (`BM25Okapi`)
- **Hybrid Search:** Reciprocal Rank Fusion (`k = 60`)
- **LLM:** Ollama (`llama3.2:3b`) or Groq (`llama-3.1-8b-instant`), selected via `LLM_PROVIDER` in `.env`
- **UI & Tooling:** Streamlit, `python-dotenv`, `pytest`

---

## Project Structure & File Responsibilities

### Configuration & Project Setup
- **`requirements.txt`** — Lists all Python dependencies (`pymupdf`, `fastembed`, `faiss-cpu`, `rank-bm25`, `ollama`, `groq`, `streamlit`, `python-dotenv`, `pytest`).
- **`.env.example`** — Template for environment variables (`LLM_PROVIDER`, `GROQ_API_KEY`, `OLLAMA_MODEL`, `GROQ_MODEL`).
- **`.gitignore`** — Excludes `.venv/`, `.env`, `index/`, `__pycache__/`, `.pytest_cache/`, and uploaded/temporary files.
- **`README.md`** — Setup instructions, how to run the indexer, CLI tools, Streamlit app, and tests.

### `rag/` Package
- **`rag/__init__.py`** — Marks `rag` as a Python package.
- **`rag/config.py`** — Loads `.env` via `python-dotenv` and defines shared constants (`DOCS_DIR`, `INDEX_DIR`, `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 120`, `EMBED_MODEL = "BAAI/bge-small-en-v1.5"`, `TOP_K`, `LLM_PROVIDER`, model names).
- **`rag/ingest.py`** — Reads PDFs page by page with `pymupdf` and splits text into overlapping chunks.
  - `extract_pages(pdf_path)`: returns `(page_number, text)` tuples for a PDF.
  - `chunk_text(text, chunk_size=800, overlap=120)`: splits text near sentence boundaries.
  - `ingest_pdfs(docs_dir)`: processes all PDFs in `docs/` into chunk dicts (`source`, `page`, `text`).
- **`rag/indexer.py`** — Embeds chunks and builds/saves the FAISS index and chunk metadata.
  - `embed(texts)`: generates L2-normalized embeddings with FastEmbed (`BAAI/bge-small-en-v1.5`).
  - `build_index(chunks, index_dir)`: creates `IndexFlatIP`, adds vectors, and writes `index/faiss.index` and `index/chunks.json`.
  - CLI (`python -m rag.indexer`): runs ingestion and indexing end-to-end.
- **`rag/retriever.py`** — Hybrid vector + keyword search using `HybridRetriever`.
  - `HybridRetriever.__init__()`: loads `index/faiss.index`, `index/chunks.json`, and builds `BM25Okapi`.
  - `vector_search(query, k)`: returns top-`k` `(chunk_id, cosine_similarity)` pairs.
  - `keyword_search(query, k)`: returns top-`k` `(chunk_id, bm25_score)` pairs.
  - `search(query, k=TOP_K)`: fuses `3 * k` candidates from each method via RRF (`k = 60`).
  - CLI (`python -m rag.retriever "question" [--compare]`): prints hybrid results and optional method comparison.
- **`rag/generator.py`** — Formats retrieved chunks into a grounded prompt and calls the configured LLM.
  - `build_prompt(query, chunks)`: instructs the LLM to answer only from context and cite `[source, p. page]`.
  - `generate_answer(query, chunks)`: dispatches to Ollama or Groq based on `LLM_PROVIDER`.

### Web App & Supporting Directories
- **`app.py`** — Streamlit web interface: PDF upload to `docs/`, "Rebuild Index" trigger, question input, grounded answer display, and expandable source citations.
- **`docs/`** — Stores uploaded course PDFs.
- **`index/`** — Auto-created directory storing `faiss.index` and `chunks.json`.
- **`tests/`** — `pytest` unit tests for chunking, indexing, retrieval, and generation.
- **`eval/`** — Evaluation scripts and sample Q&A pairs for measuring retrieval and answer quality.

---

## Build Order (One File Per Step)
1. `requirements.txt`
2. `.env.example`
3. `.gitignore`
4. `rag/__init__.py`
5. `rag/config.py`
6. `rag/ingest.py`
7. `rag/indexer.py`
8. `rag/retriever.py`
9. `rag/generator.py`
10. `app.py`
11. `tests/` (unit tests for `ingest`, `indexer`, `retriever`, `generator`)
12. `eval/` (evaluation script & sample questions)
13. `README.md`
