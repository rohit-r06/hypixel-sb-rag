# hypixel-sb-rag

An end-to-end, fully local Retrieval-Augmented Generation (RAG) system engineered to crawl the Hypixel SkyBlock Wiki via the MediaWiki API, build a local vector database, and query a local LLM (Qwen 2.5:3b) via Ollama—optimized for mid-range hardware (NVIDIA RTX 3060 6GB).

## Project Overview

The goal of this project is to combine my interests of video games and coding and build my very first lightweight, local RAG agent that acts as an helper for the game SkyBlock, created by Hypixel that runs on Minecraft.

Skyblock is a MMORPG that focuses on spending hours at a time for incremental upgrades to progress through the different worlds and unlock stronger weapons and gear. However, there is so much information that a new player is sure to be overwhelmed. I was thinking about getting back into the game but when I tried it out there was so much new content so I logged out and couldn't be bothered. This project will make sure that instead of wasting hours on a video game I will waste hours trying to optimise a video game I don't even play.

I kept the project lightweight and it now includes a Fabric mod so I can query the system from inside Minecraft at in-game speed.

## Key Features
- Incremental MediaWiki crawler (`scraper.py`) and raw HTML caching in `data/hypixel_cache.db`
- Hybrid retrieval combining GPU-accelerated `all-MiniLM-L6-v2` embeddings in ChromaDB with SQLite FTS5
- KV-backed wiki table extraction through `table_store` to preserve table content beyond MiniLM's 256-token window
- Grounded answer generation with `qwen2.5:3b` through Ollama and a local FastAPI `/ask` endpoint
- Evaluation harness for retrieval and generation quality
- Async Fabric mod bridge for `/ask`, `/loadrag`, and `/ragstatus` in Minecraft chat

## Tech Stack
- Language: Python
- Frameworks: LangChain
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (PyTorch CUDA)
- Vector DB / Keyword Search: ChromaDB / SQLite FTS5
- LLM Engine: Ollama with Qwen 2.5:3b
- API / Mod: FastAPI / Fabric Java mod
- Storage: SQLite3, ChromaDB

## Project Structure

- `src/hypixel_sb_rag/ingest/`: MediaWiki crawling, raw HTML caching, parsing, and chunking
- `src/hypixel_sb_rag/index/`: embeddings, ChromaDB indexing, SQLite FTS5, and hybrid retrieval
- `src/hypixel_sb_rag/query/`: grounded Ollama answers and the FastAPI server
- `mod/src/`: Fabric mod that sends async in-game requests to the local RAG server
- `scripts/`: ad-hoc inspection and diagnostic tools
- `data/hypixel_cache.db`: raw HTML cache, link graphs, parsed chunk metadata, and table KV storage
- `data/chroma_db/`: persistent ChromaDB vector index
- `models/all-MiniLM-L6-v2/`: locally stored embedding model
- `logs/`: scraper and chunk diagnostics
- `tests/`: automated tests

## Prerequisites & Setup

- Install Python 3.10+ and the dependencies:

  ```bash
  python -m venv .venv
  .venv\Scripts\activate  # Windows
  # source .venv/bin/activate  # Linux/WSL
  pip install -r requirements.txt
  ```

  CUDA is optional for CPU inference, but recommended for faster `all-MiniLM-L6-v2` embeddings.

- Install Ollama and pull the answer model:

  ```bash
  ollama pull qwen2.5:3b
  ```

- Store the embedding model locally at `models/all-MiniLM-L6-v2/`. The embedding loader uses `local_files_only=True`, so startup and querying do not depend on Hugging Face network access.

- For the Minecraft mod, Java 25 is required by the Fabric project:

  ```bash
  cd mod
  ./gradlew build
  ```

  Use `gradlew.bat build` on Windows. Copy `mod/build/libs/skyrag-1.0.0.jar`, or the prebuilt root `skyrag-1.0.0.jar`, into your Fabric mods folder and install the required Fabric API. When Minecraft runs on Windows and FastAPI runs in WSL, the mod can launch WSL through `wsl.exe`; keep the server on `127.0.0.1:8000` and ensure WSL localhost forwarding is enabled. The mod stores overrides in `config/skyrag.json`.

## Architecture / How It Works

**Raw HTML cache:** `scraper.py` caches raw wiki HTML and link graphs in SQLite before parsing. This separates fetching from parser and chunker iteration, so debugging can run instantly without repeatedly hitting the MediaWiki API.

**Hybrid index:** `chunker.py` produces bounded prose chunks and extracts oversized tables into `table_store`. `embeddings.py` encodes chunks with `all-MiniLM-L6-v2` into ChromaDB and rebuilds SQLite FTS5. Hybrid dense/vector and lexical retrieval combine with reciprocal rank fusion, then hydrate relevant table chunks before generation.

**Fabric bridge:** The `/ask` command in Minecraft sends an async JSON request to `POST 127.0.0.1:8000/ask`. FastAPI retrieves grounded wiki context, calls Ollama, and returns the answer and source titles to Minecraft chat.

## Running

Run commands from the repository root:

### Build the local RAG data

```bash
# Incrementally sync cached wiki pages.
python src/hypixel_sb_rag/ingest/scraper.py [--rebuild-links] [--force]

# Chunk all cached pages, inspect one title, or inspect chunk errors.
python src/hypixel_sb_rag/ingest/chunker.py [title ...] [--errors | --errors-only] [--log-path PATH] [--db-path PATH] [--no-parsed] [--limit N]

# Build or update ChromaDB and the SQLite FTS5 index.
python src/hypixel_sb_rag/index/embeddings.py [--db-path PATH] [--chroma-path PATH] [--limit N] [--batch-size N] [--query TEXT] [--top-k N]
```

- `scraper.py --rebuild-links` rebuilds the link graph; `--force` also forces a refresh of cached link data.
- `chunker.py <title>` inspects chunks for a title, `--errors`/`--errors-only` inspects logged chunk failures, and `--limit` limits a full-corpus batch.
- `embeddings.py --query TEXT` performs a test retrieval instead of rebuilding the index; `--limit` is useful for a quick partial index build.

### Query the RAG assistant

```bash
# Answer one question from the local wiki cache.
python -m hypixel_sb_rag.query.rag "/ask <question>" [--llm-model TAG] [--top-k N] [--db-path PATH] [--chroma-path PATH]

# Run the local FastAPI server used by the Minecraft mod.
python -m hypixel_sb_rag.query.rag --serve [--host HOST] [--port PORT] [--llm-model TAG] [--top-k N] [--db-path PATH] [--chroma-path PATH]
```

- `prompt` accepts the question; `/ask` is stripped automatically.
- `--serve` starts the HTTP API at `127.0.0.1:8000` by default, with `POST /ask` and `GET /health`.
- `--llm-model`, `--top-k`, `--db-path`, and `--chroma-path` override the local RAG defaults.

### Inspection and maintenance scripts

```bash
python scripts/inspect_cache.py
python scripts/inspect_pages.py [titles ...] [--ids ID [ID ...]] [--refresh] [--no-lines]
python scripts/view_error_pages.py
python scripts/test_chunk.py "<wiki title>"
bash scripts/start_server.sh
python scripts/eval_rag_output.py
python -m pytest
```

- `inspect_cache.py` prints the SQLite cache schema, stats, and cached page summary.
- `inspect_pages.py` inspects titles or IDs with parsing warnings and Markdown output; `--refresh` bypasses SQLite, and `--no-lines` removes line numbers.
- `view_error_pages.py` extracts logged parser error page IDs and re-inspects their cached HTML.
- `test_chunk.py "<wiki title>"` prints that page's entries from the SQLite `table_store`.
- `start_server.sh` launches the FastAPI RAG server with the repository virtual environment and fixed local host/port.
- `eval_rag_output.py` benchmarks retrieval and generation against `tests/eval_dataset.json`.
- `pytest` runs the automated test suite.

## Engineering Log & Key Pivots

- **Caching Raw HTML over Parsed Text:** Raw HTML and link graphs are cached before parsing, eliminating API/TCP bottlenecks during scraper and chunker debugging.
- **Smoke-Test Driven Scraper Hardening:** Automated smoke tests log leaked HTML tags, broken Markdown, and MathML `<mtext>` edge cases in `logs/potential_errors.log` across 1,000+ wiki pages.
- **KV Table Extraction for 256-Token Windows:** Large tables are stored as key-value rows in `table_store` and hydrated during retrieval, preventing MiniLM truncation of dense minion and enchantment tables.
- **Hybrid Retrieval & Prompt Guardrails for Small Models:** FTS5 plus vector retrieval, exact-title and section adjustments, table-preserving context, and strict grounding prompts reduce cross-entity hallucinations in `qwen2.5:3b`.
- **Zero-Cold-Start Local Inference & Fabric Mod:** The embedding model is preloaded from local weights and the Fabric mod starts or calls the FastAPI server asynchronously, keeping `/ask` responsive in Minecraft.

