"""
Author: RR
Purpose:
- Retrieve top-k hydrated wiki chunks via hypixel_sb_rag.index.embeddings
- Preserve exact Markdown tables from top retrieved chunks without LLM numeric drift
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
_ROMAN_TIER_RE = re.compile(r"\btier\s+(xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i|\d+)\b", re.IGNORECASE)

_OBTAINING_INTENT_RE = re.compile(
    r"\b(?:craft|crafting|obtain|get|make|recipe|materials|ingredients|cost|cumul|cumulative|unlock|buy|drop)\b",
    re.IGNORECASE,
)
_STATS_INTENT_RE = re.compile(
    r"\b(?:stats|speed|cooldown|action\s+time|storage|output|per\s+hour|per\s+day|damage|strength|health|defense)\b",
    re.IGNORECASE,
)
_CRAFTING_QUERY_RE = re.compile(
    r"\b(?:craft|crafting|recipe|cumulative\s+materials|materials\s+required\s+to\s+craft)\b",
    re.IGNORECASE,
)

_UPGRADE_INTENT_RE = re.compile(
    r"\b(?:essence|star|stars|dungeonise|dungeonize|convert|conversion|upgrade|used\s+to\s+craft|used\s+for)\b",
    re.IGNORECASE,
)


SYSTEM_PROMPT = """You are a friendly, accurate in-game Hypixel SkyBlock Wiki assistant.
Answer the player's question using ONLY facts explicitly present in the provided Wiki Context.

Rules:
1. Verify the exact subject first: check that the specific item, pet, or NPC asked by the player actually appears in the Wiki Context. NEVER invent or combine names from unrelated pages.
2. Distinguish crafting the target item vs. upgrading it into another item:
   - ONLY list crafting recipes whose **output/result** is the exact item the player asked about.
   - If a table or section shows the target item being used as an ingredient to craft a DIFFERENT, higher-tier item (for example, using an Ornate Zombie Sword to craft a Florid Zombie Sword), do NOT list that as a way to obtain the target item.
   - If the player asks how to craft an item that has NO crafting recipe in the Wiki Context (for example, a boss drop, RNG drop, minion drop, or NPC purchase like the Ender Dragon Pet), state clearly that it cannot be crafted and explain how it is actually obtained instead.
   - NEVER treat Kat pet upgrade costs, Tips, or Usage upgrades as a crafting recipe for the base item.
3. Quote table numbers, Roman numerals, and item quantities VERBATIM:
   - Copy exact numbers, drop rates, collection tiers (e.g. `Copper Ingot II`), and material quantities directly from the Wiki Context without recalculating, reformatting Roman numerals (do NOT write `II (2)`), or substituting numbers from other sections.
4. Write clear, natural sentences or 3 to 5 concise bullet points so the answer reads cleanly in Minecraft chat.
5. NEVER output raw pipe-delimited Markdown tables (`| col | col |`) in your reply; format table cells as clean bullets (`- Column: Value`).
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


def _filter_conflicting_sections(
    hits: list[tuple[Document, float]],
    query: str,
) -> list[tuple[Document, float]]:
    """
    Filter out distractor roles (`essence_upgrade`, `used_in_recipe`, and
    `stats_or_usage`) when the player asks how to obtain or craft an item,
    unless the query explicitly asks about upgrades or stats.
    """
    asks_obtaining = bool(_OBTAINING_INTENT_RE.search(query))
    asks_stats = bool(_STATS_INTENT_RE.search(query))
    asks_upgrade = bool(_UPGRADE_INTENT_RE.search(query))

    if not asks_obtaining or asks_stats:
        return hits

    filtered: list[tuple[Document, float]] = []
    for doc, score in hits:
        role = str(doc.metadata.get("chunk_role", "")).lower()
        sec = str(doc.metadata.get("section", "")).lower()

        if not asks_upgrade and (role in ("essence_upgrade", "used_in_recipe") or "essence" in sec):
            continue
        if role == "stats_or_usage" or "stats" in sec:
            continue

        filtered.append((doc, score))

    return filtered or hits



def _narrow_markdown_table_to_tier(text: str, query: str) -> str:
    """
    Preserve exact Markdown tables verbatim, but if the query specifies a single tier
    (e.g. 'Tier XII') and a multi-row tier table has an exact matching tier row,
    keep the table header plus the matched tier row so the LLM cannot read the wrong tier.
    """
    tier_match = _ROMAN_TIER_RE.search(query)
    if not tier_match:
        return text

    target_tier = tier_match.group(1).upper()
    lines = text.splitlines()
    out_lines: list[str] = []
    table_buf: list[str] = []

    def flush_table() -> None:
        if not table_buf:
            return
        if len(table_buf) < 4:
            out_lines.extend(table_buf)
            table_buf.clear()
            return

        header_rows: list[str] = []
        data_rows: list[str] = []
        seen_sep = False
        for row in table_buf:
            if _TABLE_SEP_RE.match(row.strip()):
                seen_sep = True
                header_rows.append(row)
            elif not seen_sep:
                header_rows.append(row)
            else:
                data_rows.append(row)

        matched_rows: list[str] = []
        tier_token_re = re.compile(rf"(?:^|\b|tier\s+){re.escape(target_tier)}(?:\b|$)", re.IGNORECASE)
        for r in data_rows:
            first_cell = r.strip().strip("|").split("|")[0].strip()
            clean_first = re.sub(r"\s*<br>\s*", " ", first_cell)
            if tier_token_re.search(clean_first):
                matched_rows.append(r)

        if matched_rows:
            out_lines.extend(header_rows)
            out_lines.extend(matched_rows)
        else:
            out_lines.extend(table_buf)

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


def _format_top_table_verbatim(doc: Document, query: str) -> str | None:
    """
    If the top-ranked retrieved chunk contains a Markdown table and the query asks
    for specific tabular data (such as cumulative materials for a tier), deterministically
    format the exact matched row(s) directly from the table so no numbers can drift.
    """
    if not doc.metadata.get("is_table"):
        return None

    narrowed = _narrow_markdown_table_to_tier(doc.page_content, query)
    table_lines = [
        ln.strip()
        for ln in narrowed.splitlines()
        if ln.strip().startswith("|") and ln.strip().endswith("|")
    ]
    if len(table_lines) < 3:
        return None

    # Find the column header row (the row immediately preceding the `| --- |` separator)
    sep_idx = next((i for i, ln in enumerate(table_lines) if _TABLE_SEP_RE.match(ln)), None)
    if sep_idx is None or sep_idx == 0 or sep_idx + 1 >= len(table_lines):
        return None

    headers = [
        re.sub(r"\s*<br>\s*", " / ", c.strip()).strip()
        for c in table_lines[sep_idx - 1].strip("|").split("|")
    ]
    data_rows = [
        ln for ln in table_lines[sep_idx + 1 :] if not _TABLE_SEP_RE.match(ln)
    ]
    if not data_rows or len(data_rows) > 3:
        # Only short-circuit when the table narrows cleanly to 1–3 exact rows
        return None

    title = doc.metadata.get("title", "Item")
    section = doc.metadata.get("section", "")
    formatted_blocks: list[str] = [f"From {title} ({section}):"]

    for row in data_rows:
        cells = [
            re.sub(r"\s*<br>\s*", ", ", c.strip()).strip()
            for c in row.strip("|").split("|")
        ]
        row_parts: list[str] = []
        for idx, val in enumerate(cells):
            if not val:
                continue
            col = headers[idx] if idx < len(headers) and headers[idx] else f"Column {idx + 1}"
            row_parts.append(f"- {col}: {val}")
        if row_parts:
            formatted_blocks.append("\n".join(row_parts))

    return "\n\n".join(formatted_blocks) if len(formatted_blocks) > 1 else None


def format_context(hits: list[tuple[Document, float]], query: str) -> str:
    """Format retrieved chunks preserving exact Markdown tables (narrowed to tier if specified)."""
    blocks: list[str] = []
    for idx, (doc, score) in enumerate(hits, start=1):
        title = doc.metadata.get("title", "Unknown")
        section = doc.metadata.get("section", "")
        clean_text = re.sub(r"\nLinked Pages:[^\n]*$", "", doc.page_content).strip()
        preserved_content = _narrow_markdown_table_to_tier(clean_text, query)
        blocks.append(
            f"[Source {idx} | Title: {title} | Section: {section} | Relevance: {score:.3f}]\n"
            f"{preserved_content}"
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
    1. Normalise the incoming prompt and handle casual greetings directly.
    2. Retrieve top-k chunks via hybrid ChromaDB + FTS5 search (hydrating KV tables).
    3. Filter distractor sections, preserve exact Markdown tables, and generate a grounded reply.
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

    filtered_hits = _filter_conflicting_sections(relevant_hits, query)

    top_doc, _ = filtered_hits[0]
    top_title = str(top_doc.metadata.get("title", "")).strip()

    grounding_note = ""
    if top_title and _CRAFTING_QUERY_RE.search(query):
        top_page_hits = [
            doc for doc, _ in filtered_hits
            if str(doc.metadata.get("title", "")).lower() == top_title.lower()
        ]
        has_crafting_section = any(
            "crafting" in str(doc.metadata.get("section", "")).lower()
            and "usage" not in str(doc.metadata.get("section", "")).lower()
            for doc in top_page_hits
        )
        if not has_crafting_section:
            grounding_note = (
                f"Grounding Note: According to the wiki, '{top_title}' has NO crafting recipe "
                f"(it is not craftable). Do not invent cumulative crafting materials or confuse "
                f"Kat caretaking upgrades with crafting; explain how '{top_title}' is actually obtained.\n\n"
            )

    sources = [
        {
            "title": doc.metadata.get("title", "Unknown"),
            "section": doc.metadata.get("section", ""),
            "url": doc.metadata.get("url", ""),
            "score": round(score, 4),
            "is_table": bool(doc.metadata.get("is_table", False)),
        }
        for doc, score in filtered_hits
    ]

    # Fast deterministic path when top chunk is a table that narrows cleanly to 1-3 rows
    top_doc, _ = filtered_hits[0]
    exact_table_answer = _format_top_table_verbatim(top_doc, query)
    if exact_table_answer:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "query": query,
            "answer": exact_table_answer,
            "sources": sources,
            "latency_ms": elapsed_ms,
        }

    context_str = format_context(filtered_hits, query)
    user_message = f"{grounding_note}Wiki Context:\n{context_str}\n\nPlayer Question: {query}"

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