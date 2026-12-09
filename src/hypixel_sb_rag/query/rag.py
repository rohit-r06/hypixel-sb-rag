"""
Author: RR
Purpose:
- Retrieve top-k hydrated wiki chunks via hypixel_sb_rag.index.embeddings
- Linearise Markdown tables and distinguish Crafting-To vs Crafting-From recipes
- Handle greetings/off-topic prompts naturally while grounding SkyBlock answers in retrieved context
- Support both one-shot CLI queries and a local FastAPI endpoint for a Minecraft mod
"""
import argparse
import re
import sys
import time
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

_GREETING_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|yo+|sup|greetings|howdy|good\s+(?:morning|afternoon|evening)"
    r"|who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help"
    r")[!?.,\s]*$",
    re.IGNORECASE,
)

_TABLE_SEP_RE = re.compile(r"^\|[\s:\-\|]+\|$")

SYSTEM_PROMPT = """You are a friendly, accurate in-game Hypixel SkyBlock Wiki assistant.
Answer the player's question using ONLY facts explicitly present in the provided Wiki Context.

Rules:
1. Verify the exact subject first: check that the specific item, pet, or NPC asked by the player actually appears in the Wiki Context. NEVER invent or combine names from unrelated pages (for example, if the player asks about a "Quantum Voidling Relic" and only the "Quantum" enchantment is in context, you do NOT have info on that item).
2. Separate "Crafting TO obtain" from "Crafting FROM (upgrades)" and "Stats":
   - When the player asks how to get, unlock, or craft Item X, ONLY use recipes and unlock requirements from "Obtaining" sections.
   - Do NOT list "Usage > Crafting" recipes (which consume Item X to make a higher-tier item) or "Stats" table numbers (storage, speed, or minion production figures) as crafting ingredients.
3. Preserve key specifics: always state exact drop percentages (e.g., 2%, 0.6%), unlock milestones (e.g., Museum Milestone 10, Slayer levels), and exact ingredient counts when present in the context.
4. Write natural, clear sentences or 3 to 5 concise bullet points so the answer reads well in Minecraft chat.
5. NEVER output raw Markdown tables (`| col | col |`); present stats, ingredients, and requirements in plain text or bullets.
6. Handling missing info or casual chat:
   - If the player makes casual small talk or asks a general non-SkyBlock question, reply warmly in 1-2 friendly sentences and remind them you can help with Hypixel SkyBlock items, recipes, mobs, and mechanics.
   - If the specific SkyBlock item/question is NOT in the Wiki Context, reply strictly with this exact sentence and nothing else:
     "I don't have enough information in my local SkyBlock wiki cache to answer that."
   - NEVER combine a partial answer with that fallback sentence.
"""


def normalise_query(raw_prompt: str) -> str:
    """Strip whitespace and any leading '/ask' command prefix from a player prompt."""
    cleaned = raw_prompt.strip()
    cleaned = re.sub(r"^/ask\b\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _linearise_tables_for_llm(text: str, title: str = "", section: str = "") -> str:
    """
    Convert pipe-delimited Markdown tables into explicit `Column: Value` lines
    and tag whether a table describes Crafting-To, Crafting-From, or Stats.
    """
    lines = text.splitlines()
    out_lines: list[str] = []
    table_buf: list[str] = []

    context_header = "\n".join(lines[:3]).lower()
    sec_lower = section.lower()
    is_crafting_section = "crafting" in context_header or "crafting" in sec_lower
    is_usage_section = "usage" in context_header or "usage" in sec_lower
    is_obtaining_section = "obtaining" in context_header or "obtaining" in sec_lower
    is_stats_section = "stats" in context_header or "stats" in sec_lower

    def flush_table() -> None:
        if not table_buf:
            return
        if len(table_buf) < 2:
            out_lines.extend(table_buf)
            table_buf.clear()
            return

        raw_headers = [
            re.sub(r"\s*<br>\s*", " / ", c.strip()).strip()
            for c in table_buf[0].strip().strip("|").split("|")
        ]
        data_rows = [r for r in table_buf[1:] if not _TABLE_SEP_RE.match(r.strip())]

        has_name_col = any(h.lower() == "name" for h in raw_headers)
        if title:
            if is_stats_section:
                out_lines.append(
                    f"  [Stats / Tier Production Table for {title} -> NOT crafting ingredients]:"
                )
            elif is_crafting_section:
                if is_usage_section or has_name_col:
                    out_lines.append(
                        f"  [Crafting FROM {title} -> recipes that consume {title} to make OTHER items]:"
                    )
                elif is_obtaining_section:
                    out_lines.append(
                        f"  [Crafting TO obtain {title} -> recipe and unlock requirements to create {title}]:"
                    )

        for row_idx, r in enumerate(data_rows, start=1):
            raw_cells = [
                re.sub(r"\s*<br>\s*", ", ", c.strip()).strip()
                for c in r.strip().strip("|").split("|")
            ]
            pairs: list[str] = []
            for idx, cell_val in enumerate(raw_cells):
                if not cell_val:
                    continue
                col_name = (
                    raw_headers[idx]
                    if idx < len(raw_headers) and raw_headers[idx]
                    else f"Col {idx + 1}"
                )
                if col_name.lower() == "name" and is_crafting_section:
                    col_name = "Resulting Item Crafted"
                pairs.append(f"{col_name}: {cell_val}")
            if pairs:
                out_lines.append(f"  * Row {row_idx} -> " + " | ".join(pairs))

        table_buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_buf.append(stripped)
        else:
            flush_table()
            out_lines.append(line)

    flush_table()
    return "\n".join(out_lines)


def format_context(hits: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with source headers and direction-tagged table rows."""
    blocks: list[str] = []
    for idx, (doc, score) in enumerate(hits, start=1):
        title = doc.metadata.get("title", "Unknown")
        section = doc.metadata.get("section", "")
        cleaned_content = _linearise_tables_for_llm(
            doc.page_content, title=title, section=section
        )
        blocks.append(
            f"[Source {idx} | Title: {title} | Section: {section} | Relevance: {score:.3f}]\n"
            f"{cleaned_content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_query(
    raw_prompt: str,
    embed_model: SentenceTransformer,
    llm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = RETRIEVAL_TOP_K,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
    min_score: float = 0.20,
) -> dict[str, Any]:
    """
    Execute a stateless single-turn RAG pass:
    1. Normalise the incoming prompt (e.g. '/ask ...') and handle casual greetings directly.
    2. Retrieve top-k chunks via hybrid ChromaDB + FTS5 search (hydrating KV tables).
    3. Linearise table rows and generate a natural, grounded response via Qwen 2.5:3b.
    """
    start_time = time.perf_counter()
    query = normalise_query(raw_prompt)
    if not query:
        return {
            "query": "",
            "answer": "Hey! Type a Hypixel SkyBlock question after /ask (for example: /ask how do I craft an Ornate Zombie Sword).",
            "sources": [],
            "latency_ms": 0,
        }

    if _GREETING_RE.match(query):
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "query": query,
            "answer": (
                "Hey there! I'm your local Hypixel SkyBlock Wiki assistant. "
                "Ask me about item recipes, drop chances, minions, slayer requirements, or NPCs!"
            ),
            "sources": [],
            "latency_ms": elapsed_ms,
        }

    hits = retrieve_top_k(
        query=query,
        k=top_k,
        db_path=db_path,
        chroma_path=chroma_path,
        model=embed_model,
        hydrate_tables=True,
    )

    relevant_hits = [(doc, score) for doc, score in hits if score >= min_score]
    if not relevant_hits:
        fallback_prompt = (
            f"Wiki Context: None found in cache.\n\n"
            f"Player Question: {query}"
        )
        response = ollama.chat(
            model=llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fallback_prompt},
            ],
            stream=False,
            options={
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 256,
            },
        )
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "query": query,
            "answer": response.message.content.strip(),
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
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 512,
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