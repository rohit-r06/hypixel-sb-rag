"""
Author: RR
Purpose:
- Retrieve top-k hydrated wiki chunks via hypixel_sb_rag.index.embeddings
- Generate a single-turn, context-grounded response using Qwen 2.5:3b via Ollama
- Support both one-shot CLI queries and a local FastAPI endpoint for a Minecraft mod
"""
import argparse
import re
import sys
import time
import fastapi
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

if __package__ in (None, "") or __package__.startswith("src."):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ollama
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from hypixel_sb_rag.config import (
    CHROMA_PATH,
    DB_PATH,
    EMBED_MODEL_NAME,
    RETRIEVAL_TOP_K,
)
from hypixel_sb_rag.index.embeddings import load_embedding_model, retrieve_top_k

DEFAULT_LLM_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """You are an in-game Hypixel SkyBlock Wiki assistant.
Answer the player's question using ONLY the provided wiki context.
- Be concise and direct so the answer reads cleanly in Minecraft chat.
- Use bullet points or compact Markdown tables for stats, recipes, and comparisons.
- Cite the source wiki page title(s) at the end of your response.
- If the provided context does not contain the answer, reply strictly with:
  "I don't have enough information in my local SkyBlock wiki cache to answer that."
"""


def normalise_query(raw_prompt: str) -> str:
    """Strip whitespace and any leading '/ask' command prefix from a player prompt."""
    cleaned = raw_prompt.strip()
    cleaned = re.sub(r"^/ask\b\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def format_context(hits: list[tuple[Document, float]]) -> str:
    """Format retrieved (and SQLite-hydrated) chunks with source metadata headers."""
    blocks: list[str] = []
    for idx, (doc, score) in enumerate(hits, start=1):
        title = doc.metadata.get("title", "Unknown")
        section = doc.metadata.get("section", "")
        url = doc.metadata.get("url", "")
        blocks.append(
            f"[Source {idx} | Title: {title} | Section: {section} | Score: {score:.3f} | URL: {url}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_query(
    raw_prompt: str,
    embed_model: SentenceTransformer,
    llm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = RETRIEVAL_TOP_K,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
    min_score: float = 0.25,
) -> dict[str, Any]:
    """
    Execute a stateless single-turn RAG pass:
    1. Normalise the incoming prompt (e.g. '/ask ...').
    2. Retrieve top-k chunks via MiniLM + ChromaDB (hydrating KV tables from SQLite).
    3. Pass grounded context to Qwen 2.5:3b via Ollama and return a structured payload.
    """
    start_time = time.perf_counter()
    query = normalise_query(raw_prompt)
    if not query:
        return {
            "query": "",
            "answer": "Please provide a question after /ask.",
            "sources": [],
            "latency_ms": 0,
        }

    hits = retrieve_top_k(
        query=query,
        k=top_k,
        db_path=db_path,
        chroma_path=chroma_path,
        model=embed_model,
        hydrate_tables=True,
    )

    # Filter out completely unrelated hits if the vector store has no close match
    relevant_hits = [(doc, score) for doc, score in hits if score >= min_score]
    if not relevant_hits:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "query": query,
            "answer": "I don't have enough information in my local SkyBlock wiki cache to answer that.",
            "sources": [],
            "latency_ms": elapsed_ms,
        }

    context_str = format_context(relevant_hits)
    user_message = f"Wiki Context:\n{context_str}\n\nPlayer Question: {query}"

    response = ollama.chat(
        model=llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        stream=False,
        options={
            "temperature": 0.1,
            "num_ctx": 4096,
        },
    )

    sources = [
        {
            "title": doc.metadata.get("title", "Unknown"),
            "section": doc.metadata.get("section", ""),
            "url": doc.metadata.get("url", ""),
            "score": round(score, 4),
            "is_table": bool(doc.metadata.get("is_table", False)),
        }
        for doc, score in relevant_hits
    ]

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    return {
        "query": query,
        "answer": response.message.content.strip(),
        "sources": sources,
        "latency_ms": elapsed_ms,
    }


def create_app(
    llm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = RETRIEVAL_TOP_K,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
):
    """Build a lightweight FastAPI service that keeps MiniLM warm in VRAM for Java mod requests."""
    from fastapi import FastAPI
    from pydantic import BaseModel

    state: dict[str, Any] = {}
    default_top_k = top_k

    class AskRequest(BaseModel):
        prompt: str
        top_k: int = default_top_k

    class AskResponse(BaseModel):
        query: str
        answer: str
        sources: list[dict[str, Any]]
        latency_ms: int

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["embed_model"] = load_embedding_model(model_name=EMBED_MODEL_NAME)
        yield
        state.clear()

    app = FastAPI(title="Hypixel SkyBlock Local RAG", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "llm_model": llm_model}

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(req: AskRequest) -> dict[str, Any]:
        return answer_query(
            raw_prompt=req.prompt,
            embed_model=state["embed_model"],
            llm_model=llm_model,
            top_k=req.top_k,
            db_path=db_path,
            chroma_path=chroma_path,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the Hypixel SkyBlock RAG pipeline via CLI or local HTTP server."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Single prompt to answer (e.g. '/ask how do i get a tier xii flower minion').",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start a local FastAPI server on 127.0.0.1 for async Java mod requests.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for --serve (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for --serve (default: 8000).",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"Ollama model tag (default: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_TOP_K,
        help=f"Number of chunks to retrieve (default: {RETRIEVAL_TOP_K}).",
    )
    parser.add_argument(
        "--db-path",
        default=DB_PATH,
        help=f"Path to SQLite database (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--chroma-path",
        default=CHROMA_PATH,
        help=f"Path to ChromaDB persistence directory (default: {CHROMA_PATH}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.serve:
        import uvicorn

        api_app = create_app(
            llm_model=args.llm_model,
            top_k=args.top_k,
            db_path=args.db_path,
            chroma_path=args.chroma_path,
        )
        uvicorn.run(api_app, host=args.host, port=args.port)
    else:
        raw_input_prompt = " ".join(args.prompt).strip()
        if not raw_input_prompt:
            print("Usage: python -m hypixel_sb_rag.query.rag '/ask <question>' OR --serve")
            sys.exit(1)

        model = load_embedding_model(model_name=EMBED_MODEL_NAME)
        result = answer_query(
            raw_prompt=raw_input_prompt,
            embed_model=model,
            llm_model=args.llm_model,
            top_k=args.top_k,
            db_path=args.db_path,
            chroma_path=args.chroma_path,
        )
        print(f"\n[Query]: {result['query']} ({result['latency_ms']} ms)\n")
        print(result["answer"])
        if result["sources"]:
            print("\n[Retrieved Sources]:")
            for src in result["sources"]:
                print(
                    f" - {src['title']} | {src['section']} "
                    f"(score={src['score']}, table={src['is_table']})"
                )