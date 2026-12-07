# hypixel-sb-rag

An end-to-end, fully local Retrieval-Augmented Generation (RAG) system engineered to crawl the Hypixel SkyBlock Wiki via the MediaWiki API, build a local vector database, and query a local LLM (Qwen 2.5:3b) via Ollama—optimized for mid-range hardware (NVIDIA RTX 3060 6GB).

## Project Overview

The goal of this project is to combine my interests of video games and coding and build my very first lightweight, local RAG agent that acts as an helper for the game SkyBlock, created by Hypixel that runs on Minecraft.

Skyblock is a MMORPG that focuses on spending hours at a time for incremental upgrades to progress through the different worlds and unlock stronger weapons and gear. However, there is so much information that a new player is sure to be overwhelmed. I was thinking about getting back into the game but when I tried it out there was so much new content so I logged out and couldn't be bothered. This project will make sure that instead of wasting hours on a video game I will waste hours trying to optimise a video game I don't even play.

I opted to make this project as lightweight as possible since I didn't have a lot of storage on my computer and I didn't want a slow program. It should be something that eventually can be ported as a mod in Java into the game so that I can query the system from within the game at rapid speed.

## Key Features
- Incremental MediaWiki crawler (`scraper.py`) and a local SQLite cache (`data/hypixel_cache.db`)
- Parse information into structured text and chunk with `RecursiveCharacterTextSplitter` to preserve granular information
- Generates embeddings (GPU-accelerated) using `all-MiniLM-L6-v2` and stores in ChromaDB
- Retrieves the top four relevant chunks with metadata; Ollama-backed answer generation is the next stage

## Tech Stack
- Language: Python
- Frameworks: LangChain
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (PyTorch CUDA)
- Vector DB: ChromaDB
- LLM Engine: Qwen 2.5:3b
- Storage/Cache: SQLite3

## Project Structure

- `src/hypixel_sb_rag/ingest/`: wiki scraping and chunking
- `src/hypixel_sb_rag/index/`: embeddings and ChromaDB indexing/retrieval
- `src/hypixel_sb_rag/query/`: planned local RAG answer generation
- `scripts/`: ad-hoc inspection and diagnostic tools
- `tests/`: automated tests
- `data/` and `logs/`: local state; both are gitignored

## Running

Run commands from the repository root:

```bash
python src/hypixel_sb_rag/ingest/scraper.py
python src/hypixel_sb_rag/ingest/chunker.py
python src/hypixel_sb_rag/index/embeddings.py
python -m pytest
```

The package CLIs and inspection scripts also work when run by file path, for example:

```bash
python scripts/inspect_cache.py
```

