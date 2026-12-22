"""
Author: RR
Python Version: 3.10.12
Purpose:
- Take parsed wiki page and chunk it
- Chunk by markdown headers to preserve section hierarchy
- Coalesce small adjacent prose/list blocks and prepend page/section context
- Keep small tables inline; store oversized tables in SQLite KV store and embed compact semantic keys
- Return LangChain Document chunks with ChromaDB-ready metadata
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import logging
import os
import random
import re
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from hypixel_sb_rag.config import (
    CHUNK_ERROR_LOG_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DB_PATH,
)
from hypixel_sb_rag.ingest.scraper import (
    init_db,
    get_single_page,
    parse_raw_html,
    should_ignore_title,
)

CHUNK_LOG_PATH = CHUNK_ERROR_LOG_PATH


HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
]

_WORKER_MD_SPLITTER: MarkdownHeaderTextSplitter | None = None
_WORKER_RECURSIVE_SPLITTER: RecursiveCharacterTextSplitter | None = None


_JUNK_META_TITLES = {"hypixel skyblock wiki", "minecraft wiki"}
_JUNK_META_PREFIXES = (
    "hypixel skyblock wiki:",
    "hypixel skyblock wiki/",
    "minecraft wiki:",
)


def _is_meta_wiki_title(title: str) -> bool:
    lower = title.strip().lower()
    return lower in _JUNK_META_TITLES or lower.startswith(_JUNK_META_PREFIXES)



def _create_splitters(
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter]:
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n• ", "\n> ", "\n", ". ", " ", ""],
        keep_separator=True,
    )
    return md_splitter, recursive_splitter


def _initialize_chunk_worker(chunk_size: int, chunk_overlap: int) -> None:
    global _WORKER_MD_SPLITTER, _WORKER_RECURSIVE_SPLITTER
    _WORKER_MD_SPLITTER, _WORKER_RECURSIVE_SPLITTER = _create_splitters(
        chunk_size,
        chunk_overlap,
    )


def _chunk_raw_page(
    raw_page: dict,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[dict, list[Document], list[dict]] | None:
    page_data = parse_raw_html(raw_page)
    if not page_data:
        return None

    page_tables: list[dict] = []
    docs = chunk_page(
        page_data,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        table_records=page_tables,
        md_splitter=_WORKER_MD_SPLITTER,
        recursive_splitter=_WORKER_RECURSIVE_SPLITTER,
    )
    return page_data, docs, page_tables


def init_table_store(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS table_store (
                table_id TEXT PRIMARY KEY,
                page_id INTEGER NOT NULL,
                revid INTEGER NOT NULL,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                section_path TEXT NOT NULL DEFAULT '',
                chunk_role TEXT NOT NULL DEFAULT '',
                table_kind TEXT NOT NULL DEFAULT '',
                table_caption TEXT NOT NULL DEFAULT '',
                table_columns TEXT NOT NULL DEFAULT '',
                row_keys TEXT NOT NULL DEFAULT '',
                row_count INTEGER NOT NULL DEFAULT 0,
                table_markdown TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(table_store)").fetchall()
        }
        migrations = [
            ("section_path", "TEXT NOT NULL DEFAULT ''"),
            ("chunk_role", "TEXT NOT NULL DEFAULT ''"),
            ("table_kind", "TEXT NOT NULL DEFAULT ''"),
            ("table_caption", "TEXT NOT NULL DEFAULT ''"),
            ("table_columns", "TEXT NOT NULL DEFAULT ''"),
            ("row_keys", "TEXT NOT NULL DEFAULT ''"),
            ("row_count", "INTEGER NOT NULL DEFAULT 0"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE table_store ADD COLUMN {col_name} {col_def}")

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_table_store_page_id ON table_store (page_id)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_table_store_table_kind ON table_store (table_kind)
        """)


def save_table_kv_store(
    table_records: list[dict],
    db_path: str = DB_PATH,
    cleared_page_ids: list[int] | None = None,
) -> None:
    init_table_store(db_path)
    ids_to_clear = set(cleared_page_ids or [])
    ids_to_clear.update(int(r["page_id"]) for r in table_records)
    if ids_to_clear:
        clear_page_tables(list(ids_to_clear), db_path=db_path)

    if not table_records:
        return

    normalised_rows = [
        {
            "table_id": r["table_id"],
            "page_id": r["page_id"],
            "revid": r["revid"],
            "title": r["title"],
            "section": r["section"],
            "section_path": r.get("section_path", ""),
            "chunk_role": r.get("chunk_role", ""),
            "table_kind": r.get("table_kind", ""),
            "table_caption": r.get("table_caption", ""),
            "table_columns": r.get("table_columns", ""),
            "row_keys": r.get("row_keys", ""),
            "row_count": int(r.get("row_count", 0)),
            "table_markdown": r["table_markdown"],
        }
        for r in table_records
    ]

    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO table_store (
                table_id, page_id, revid, title, section,
                section_path, chunk_role, table_kind, table_caption,
                table_columns, row_keys, row_count, table_markdown, created_at
            )
            VALUES (
                :table_id, :page_id, :revid, :title, :section,
                :section_path, :chunk_role, :table_kind, :table_caption,
                :table_columns, :row_keys, :row_count, :table_markdown, CURRENT_TIMESTAMP
            )
            """,
            normalised_rows,
        )


def clear_page_tables(page_ids: list[int], db_path: str = DB_PATH) -> None:
    if not page_ids:
        return
    init_table_store(db_path)
    unique_ids = sorted({int(pid) for pid in page_ids})
    placeholders = ", ".join("?" for _ in unique_ids)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"DELETE FROM table_store WHERE page_id IN ({placeholders})", unique_ids)


def resolve_table_chunks(
    docs: list[Document],
    db_path: str = DB_PATH,
    table_lookup: dict[str, str] | None = None,
) -> list[Document]:
    """
    Hydrate retrieved LangChain Documents: for any chunk with `is_table=True`,
    swap `page_content` from the compact semantic key back to the full Markdown table.
    """
    needed_ids = [
        str(d.metadata["table_id"])
        for d in docs
        if d.metadata.get("is_table") and d.metadata.get("table_id")
    ]
    if not needed_ids:
        return docs

    resolved_map: dict[str, str] = dict(table_lookup) if table_lookup else {}
    missing_ids = [tid for tid in needed_ids if tid not in resolved_map]

    if missing_ids:
        init_table_store(db_path)
        placeholders = ", ".join("?" for _ in missing_ids)
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                f"SELECT table_id, table_markdown FROM table_store WHERE table_id IN ({placeholders})",
                missing_ids,
            ).fetchall()
            for tid, md in rows:
                resolved_map[tid] = md

    hydrated: list[Document] = []
    for doc in docs:
        tid = str(doc.metadata.get("table_id", ""))
        if doc.metadata.get("is_table") and tid in resolved_map:
            hydrated.append(
                Document(
                    page_content=resolved_map[tid],
                    metadata=dict(doc.metadata),
                )
            )
        else:
            hydrated.append(doc)

    return hydrated


# === CHUNKING HELPERS ===
def _split_leading_headers(text: str) -> tuple[str, str]:
    """
    Separate consecutive Markdown heading lines at the top of a section from
    the remaining body text without relying on character-offset slicing.
    """
    header_lines: list[str] = []
    body_lines: list[str] = []
    in_headers = True

    for line in text.splitlines():
        stripped = line.strip()
        if in_headers:
            if not stripped:
                continue
            if re.match(r"^#{1,6}\s+", stripped):
                header_lines.append(stripped)
                continue
            in_headers = False
        body_lines.append(line)

    return "\n".join(header_lines), "\n".join(body_lines).strip()


def _merge_infobox_sections(header_docs: list[Document], max_chars: int) -> list[Document]:
    """
    Coalesce consecutive `### Infobox Summary` sub-sections (`#### Item Properties`,
    `#### Materials`, etc.) into a single Document when they fit within `max_chars`.
    """
    merged: list[Document] = []
    infobox_buffer: list[Document] = []
    buffer_len = 0

    def flush_infobox():
        nonlocal infobox_buffer, buffer_len
        if not infobox_buffer:
            return
        combined_text = "\n\n".join(d.page_content.strip() for d in infobox_buffer)
        merged.append(
            Document(
                page_content=combined_text,
                metadata={
                    "h1": infobox_buffer[0].metadata.get("h1", ""),
                    "h2": infobox_buffer[0].metadata.get("h2", ""),
                    "h3": "Infobox Summary",
                    "h4": "",
                },
            )
        )
        infobox_buffer = []
        buffer_len = 0

    for doc in header_docs:
        is_infobox = doc.metadata.get("h3") == "Infobox Summary"
        text = doc.page_content.strip()
        if not text:
            continue

        if is_infobox:
            added_len = len(text) + (2 if infobox_buffer else 0)
            if infobox_buffer and buffer_len + added_len > max_chars:
                flush_infobox()
            infobox_buffer.append(doc)
            buffer_len += len(text) + (2 if len(infobox_buffer) > 1 else 0)
        else:
            flush_infobox()
            merged.append(doc)

    flush_infobox()
    return merged


_LIST_ITEM_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\|[\s:\-\|]+\|$")
_CONTEXT_PREFIX_RE = re.compile(r"^Page:\s+.+\|\s*Section:\s+.+$")


def _count_table_cols(row: str) -> int:
    unescaped = re.sub(r"\\\|", "", row.strip())
    return max(1, unescaped.count("|") - 1)


def _split_blocks(section_text: str) -> list[tuple[str, str]]:
    """
    Separate a section into ordered ('prose', text), ('list', text), and ('table', text) blocks,
    splitting adjacent Markdown tables whenever column counts change or a new table header starts.
    """
    blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_type: str | None = None
    current_table_cols: int | None = None
    current_table_has_sep = False

    lines = section_text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if current_lines:
                if current_type == "table":
                    block_text = "\n".join(current_lines).strip()
                    if block_text:
                        blocks.append(("table", block_text))
                    current_lines = []
                    current_type = None
                    current_table_cols = None
                    current_table_has_sep = False
                else:
                    current_lines.append(line)
            continue

        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        is_list_line = bool(_LIST_ITEM_RE.match(stripped)) or (
            current_type == "list" and line.startswith((" ", "\t"))
        )

        if is_table_line:
            line_type = "table"
        elif is_list_line:
            line_type = "list"
        else:
            line_type = "prose"

        if current_type == "table" and line_type == "table":
            cols = _count_table_cols(stripped)
            is_sep = bool(_TABLE_SEP_RE.match(stripped))
            next_stripped = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            starts_new_table = (
                (current_table_cols is not None and cols != current_table_cols)
                or (
                    current_table_has_sep
                    and not is_sep
                    and bool(_TABLE_SEP_RE.match(next_stripped))
                )
            )
            if starts_new_table:
                block_text = "\n".join(current_lines).strip()
                if block_text:
                    blocks.append(("table", block_text))
                current_lines = [line]
                current_table_cols = cols
                current_table_has_sep = is_sep
                continue

            current_lines.append(line)
            if is_sep:
                current_table_has_sep = True
            continue

        if current_type is None:
            current_type = line_type
            current_lines.append(line)
            if line_type == "table":
                current_table_cols = _count_table_cols(stripped)
                current_table_has_sep = bool(_TABLE_SEP_RE.match(stripped))
        elif line_type == current_type:
            current_lines.append(line)
        else:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                blocks.append((current_type, block_text))
            current_type = line_type
            current_lines = [line]
            if line_type == "table":
                current_table_cols = _count_table_cols(stripped)
                current_table_has_sep = bool(_TABLE_SEP_RE.match(stripped))
            else:
                current_table_cols = None
                current_table_has_sep = False

    if current_lines:
        block_text = "\n".join(current_lines).strip()
        if block_text:
            blocks.append((current_type or "prose", block_text))

    return blocks


def _coalesce_text_blocks(
    blocks: list[tuple[str, str]],
    header_overhead: int,
    max_chars: int,
) -> list[tuple[str, str]]:
    """
    Merge consecutive 'prose' and 'list' blocks within a section when their combined
    length (including section/page headers) fits within `max_chars`. This prevents
    Infoboxes and short prose+bullet explanations from shattering into micro-chunks.
    """
    coalesced: list[tuple[str, str]] = []
    text_buffer: list[str] = []
    buffer_len = 0

    def flush_buffer() -> None:
        nonlocal text_buffer, buffer_len
        if not text_buffer:
            return
        coalesced.append(("prose", "\n\n".join(text_buffer)))
        text_buffer = []
        buffer_len = 0

    for b_type, b_text in blocks:
        if b_type in ("prose", "list"):
            sep_len = 2 if text_buffer else 0
            projected_len = header_overhead + buffer_len + sep_len + len(b_text)
            if text_buffer and projected_len > max_chars:
                flush_buffer()
            text_buffer.append(b_text)
            buffer_len += (2 if len(text_buffer) > 1 else 0) + len(b_text)
        else:
            flush_buffer()
            coalesced.append((b_type, b_text))

    flush_buffer()
    return coalesced


def _extract_trailing_list_caption(prose_text: str) -> tuple[str, str]:
    """
    If a prose block ends with a short standalone label line (such as
    'List of Enchantments') immediately before a list block, detach it so it
    can serve as the list's caption/table column header.
    """
    paragraphs = [p.strip() for p in prose_text.split("\n\n") if p.strip()]
    if len(paragraphs) < 2:
        return prose_text, ""

    candidate = paragraphs[-1]
    if (
        len(candidate) <= 100
        and "\n" not in candidate
        and not candidate.endswith((".", "!", "?"))
        and not candidate.startswith(("#", "|", ">", "•", "-", "*"))
    ):
        return "\n\n".join(paragraphs[:-1]).strip(), candidate

    return prose_text, ""


def _list_to_markdown_table(list_text: str, column_title: str = "Items") -> str:
    """
    Convert a bulleted or numbered list block into a single-column Markdown table
    so oversized lists can be stored in the SQLite KV store and indexed via semantic keys.
    """
    items: list[str] = []
    for raw_line in list_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = _LIST_ITEM_RE.match(stripped)
        if match:
            items.append(match.group(1).strip().replace("|", "\\|"))
        elif items:
            continuation = stripped.replace("|", "\\|")
            items[-1] = f"{items[-1]} <br> {continuation}"
        else:
            items.append(stripped.replace("|", "\\|"))

    header_label = (column_title or "Items").replace("|", "\\|").strip()
    md_lines = [f"| {header_label} |", "| --- |"]
    for item in items:
        md_lines.append(f"| {item} |")
    return "\n".join(md_lines)


_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_DATA_CELL_RE = re.compile(
    r"(?:\b\d+-star\b|^[+\-]?\d[\d,.]*(?:\s*(?:coins?|%|x|s|m|k))?$|\b\d[\d,.]*x\s+\w|\b\d[\d,.]*\s*(?:coins?|%)\b)",
    re.IGNORECASE,
)


def _split_table_cells(row: str) -> list[str]:
    inner = row.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|") and not inner.endswith("\\|"):
        inner = inner[:-1]
    return [c.replace("\\|", "|").strip() for c in _UNESCAPED_PIPE_RE.split(inner)]


def _is_table_banner_row(row: str) -> bool:
    """Return True if a Markdown table row has content only in its first column."""
    cells = _split_table_cells(row)
    return len(cells) > 1 and bool(cells[0]) and all(c == "" for c in cells[1:])


def _looks_like_data_row(row: str) -> bool:
    """Return True if a row contains numeric/star/cost values rather than column labels."""
    non_empty = [
        re.sub(r"\s*<br>\s*", " ", c).strip()
        for c in _split_table_cells(row)
        if c.strip()
    ]
    if not non_empty:
        return False
    data_hits = sum(1 for c in non_empty if _DATA_CELL_RE.search(c))
    return data_hits >= 1 and (data_hits / len(non_empty)) >= 0.5


def _strip_title_prefix(title: str, heading: str) -> str:
    h_clean = heading.strip()
    if not h_clean:
        return ""
    prefix = f"{title.strip()} - "
    if h_clean.lower().startswith(prefix.lower()):
        return h_clean[len(prefix):].strip()
    return h_clean


def _build_section_path(title: str, h_meta: dict[str, str]) -> str:
    parts: list[str] = []
    for key in ("h2", "h3", "h4"):
        part = _strip_title_prefix(title, h_meta.get(key, ""))
        if part and (not parts or part.lower() != parts[-1].lower()):
            parts.append(part)
    if parts:
        return " > ".join(parts)
    h1_part = _strip_title_prefix(title, h_meta.get("h1", ""))
    return h1_part or "Overview"


def _format_context_prefix(title: str, h_meta: dict[str, str]) -> str:
    return f"Page: {title} | Section: {_build_section_path(title, h_meta)}"


def _classify_chunk_role(title: str, section_path: str, chunk_text: str) -> str:
    """
    Classify a chunk's semantic role from its stripped heading path and body text
    so downstream retrieval separates obtaining recipes from usage/upgrade recipes.
    """
    path_lower = section_path.lower()
    title_lower = title.strip().lower()
    body_lower = chunk_text.lower()

    # 1. Essence / Dungeon star upgrades (guarded against pages titled "... Essence")
    if (
        re.search(r"\bessence\b", path_lower)
        or any(k in path_lower for k in ("star upgrad", "dungeoniz", "dungeonis", "master star"))
        or ("1-star" in body_lower and "essence" in body_lower and "5-star" in body_lower)
    ):
        if not (
            "obtaining" in path_lower
            and "1-star" not in body_lower
            and "crafting" not in path_lower
            and "upgrad" not in path_lower
        ):
            return "essence_upgrade"

    # 2. Recipes/upgrades consuming the target item as an ingredient
    is_under_usage = any(k in path_lower for k in ("usage", "used in", "used for", "upgrades into"))
    is_under_obtaining = "obtaining" in path_lower
    has_recipe_term = (
        any(k in path_lower for k in ("crafting", "recipe", "ingredient", "forging", "upgrad"))
        or bool(re.search(r"\bforge\b", path_lower))
    )

    if is_under_usage and has_recipe_term:
        return "used_in_recipe"

    if has_recipe_term and not is_under_obtaining:
        if any(
            phrase in body_lower
            for phrase in (
                "used to craft",
                "used in crafting",
                "can be used to craft",
                "used to forge",
                "used to upgrade",
            )
        ):
            return "used_in_recipe"

        non_header_lines = [
            ln.strip()
            for ln in chunk_text.splitlines()
            if ln.strip() and not ln.strip().startswith(("#", "Page:"))
        ]
        for line in non_header_lines[:3]:
            clean = line.strip("|*• ").strip().lower()
            if (
                clean
                and clean != title_lower
                and title_lower in clean
                and any(w in clean for w in ("florid", "extractor", "refined", "upgraded", "max"))
            ):
                return "used_in_recipe"

    # 3. Recipes that produce the target item
    if any(k in path_lower for k in ("crafting", "recipe", "forging")) or re.search(r"\bforge\b", path_lower):
        return "obtaining_craft"

    # 4. Non-crafting acquisition methods
    if any(
        k in path_lower
        for k in (
            "obtaining", "purchase", "purchasing", "reward",
            "collection", "drop", "shop", "auction", "museum",
        )
    ):
        return "obtaining_other"

    # 5. Usage, stats, abilities
    if any(
        k in path_lower
        for k in ("usage", "stats", "ability", "abilities", "perk", "mechanic", "scaling")
    ):
        return "stats_or_usage"

    return "overview"


def _classify_table_kind(
    chunk_role: str,
    section_path: str,
    caption: str,
    col_names: list[str],
    row_keys: list[str],
    is_converted_list: bool = False,
) -> str:
    if is_converted_list:
        return "list_converted"

    path_lower = section_path.lower()
    cap_lower = caption.lower()
    cols_lower = " ".join(col_names).lower()
    rows_lower = " ".join(row_keys).lower()
    header_blob = f"{path_lower} {cap_lower} {cols_lower}"

    if chunk_role == "essence_upgrade" or (
        ("essence" in header_blob or "1-star" in rows_lower)
        and ("star" in header_blob or "1-star" in rows_lower or "essence" in cols_lower)
    ):
        return "essence_upgrade"

    if chunk_role == "used_in_recipe" or any(
        k in header_blob for k in ("used to craft", "used in crafting", "upgrades into")
    ):
        return "used_in_recipe"

    if (
        any(k in cols_lower for k in ("action time", "cooldown", "time between actions"))
        or (
            "tier" in cols_lower
            and any(k in cols_lower for k in ("storage", "output", "material", "cumulative", "cost", "ingredient"))
        )
        or ("minion" in path_lower and "tier" in rows_lower)
    ):
        return "minion_tiers"

    if chunk_role == "obtaining_craft" or any(
        k in header_blob for k in ("recipe", "ingredients", "crafting materials", "forge recipe")
    ):
        return "crafting_recipe"

    if any(
        k in header_blob
        for k in ("drop chance", "drop rate", "loot", "drops", "chest", "rng", "collection", "milestone")
    ):
        return "drops_loot"

    if any(
        k in header_blob
        for k in ("shop", "price", "npc", "purchase", "purchasing", "auction", "buy cost")
    ):
        return "pricing_shop"

    if chunk_role == "stats_or_usage" or any(
        k in cols_lower
        for k in ("level", "rarity", "health", "defense", "strength", "damage", "crit", "stat")
    ):
        return "stats_scaling"

    return "general"


def _extract_table_metadata(
    table_text: str,
    block_caption: str,
    section_path: str,
    chunk_role: str,
    is_converted_list: bool = False,
) -> dict[str, str | int]:
    """
    Parse structural metadata from a Markdown table (handling optional 1-column
    summary cards and banner rows directly above data rows).
    """
    card_summary = ""
    target_table = table_text.strip()

    sub_tables = [t.strip() for t in target_table.split("\n\n") if t.strip()]
    if (
        len(sub_tables) == 2
        and _count_table_cols(sub_tables[0].splitlines()[0]) == 1
        and _count_table_cols(sub_tables[1].splitlines()[0]) > 1
    ):
        card_rows = [
            " | ".join(c for c in _split_table_cells(r) if c)
            for r in sub_tables[0].splitlines()
            if r.strip() and not _TABLE_SEP_RE.match(r.strip())
        ]
        if card_rows:
            card_summary = re.sub(r"\s*<br>\s*", "; ", " | ".join(card_rows))
        target_table = sub_tables[1]

    rows = [r.strip() for r in target_table.splitlines() if r.strip()]
    if not rows:
        fallback_cap = re.sub(r"\s+", " ", block_caption).strip()[:150]
        return {
            "caption": fallback_cap,
            "columns": "",
            "row_keys": "",
            "row_count": 0,
            "card_summary": card_summary,
            "table_kind": "list_converted" if is_converted_list else "general",
            "sample_rows": "",
        }

    has_separator = len(rows) > 1 and bool(_TABLE_SEP_RE.match(rows[1]))
    header_end = 2 if has_separator else 1
    if (
        has_separator
        and len(rows) > 3
        and _is_table_banner_row(rows[0])
        and not _is_table_banner_row(rows[2])
        and not _looks_like_data_row(rows[2])
    ):
        header_end = 3

    header_rows = rows[:header_end]
    data_rows = [r for r in rows[header_end:] if not _TABLE_SEP_RE.match(r)]

    banner_title = ""
    col_header_row = header_rows[0]
    if _is_table_banner_row(header_rows[0]):
        banner_cells = [c for c in _split_table_cells(header_rows[0]) if c]
        banner_title = re.sub(r"\s*<br>\s*", " / ", banner_cells[0]).strip() if banner_cells else ""
        if len(header_rows) >= 3:
            col_header_row = header_rows[2]
        else:
            col_header_row = ""

    col_names = (
        [
            re.sub(r"\s*<br>\s*", " / ", c).strip()
            for c in _split_table_cells(col_header_row)
            if c.strip()
        ]
        if col_header_row
        else []
    )

    clean_caption = banner_title or re.sub(r"\s+", " ", block_caption.splitlines()[-1].rstrip(":")).strip() if (banner_title or block_caption.strip()) else ""

    row_keys: list[str] = []
    if not is_converted_list:
        seen_keys: set[str] = set()
        for r in data_rows:
            first_non_empty = next((c for c in _split_table_cells(r) if c.strip()), "")
            key_label = re.sub(r"\s*<br>\s*", " ", first_non_empty).strip()
            if key_label and len(key_label) <= 40:
                norm = key_label.lower()
                if norm not in seen_keys:
                    seen_keys.add(norm)
                    row_keys.append(key_label)

    table_kind = _classify_table_kind(
        chunk_role=chunk_role,
        section_path=section_path,
        caption=clean_caption,
        col_names=col_names,
        row_keys=row_keys,
        is_converted_list=is_converted_list,
    )

    sample_indices: list[int] = []
    if data_rows:
        sample_indices.append(0)
        if len(data_rows) > 2:
            sample_indices.append(len(data_rows) // 2)
        if len(data_rows) > 1:
            sample_indices.append(len(data_rows) - 1)

    sample_lines: list[str] = []
    for s_idx in sample_indices:
        clean_row = re.sub(r"\s*<br>\s*", "; ", data_rows[s_idx])
        if len(clean_row) > 220:
            clean_row = clean_row[:217].rstrip() + "..."
        sample_lines.append(f"Row {s_idx + 1}: {clean_row}")

    joined_keys = ", ".join(row_keys)
    if len(joined_keys) > 300:
        joined_keys = joined_keys[:297].rstrip(", ") + "..."

    joined_cols = " | ".join(col_names)
    if len(joined_cols) > 300:
        joined_cols = joined_cols[:297].rstrip(" |") + "..."

    return {
        "caption": clean_caption[:150],
        "columns": joined_cols,
        "row_keys": joined_keys,
        "row_count": len(data_rows),
        "card_summary": card_summary,
        "table_kind": table_kind,
        "sample_rows": "\n".join(sample_lines),
    }


def _build_table_semantic_key(
    table_text: str,
    header_prefix: str,
    table_meta: dict[str, str | int] | None = None,
    max_chars: int = 950,
) -> str:
    """
    Build a dense, MiniLM-sized semantic summary of an oversized Markdown table
    (headings, kind, caption, columns, row keys, and boundary rows) for vector indexing.
    """
    meta = table_meta or _extract_table_metadata(
        table_text=table_text,
        block_caption="",
        section_path="",
        chunk_role="overview",
    )

    parts: list[str] = []
    if header_prefix:
        parts.append(header_prefix.strip())
    if meta["card_summary"]:
        parts.append(str(meta["card_summary"]))

    kind_label = f" [{meta['table_kind']}]" if meta["table_kind"] else ""
    table_label = f"Table{kind_label}: {meta['caption']}" if meta["caption"] else f"Table{kind_label}"
    parts.append(f"{table_label} ({meta['row_count']} rows)")

    if meta["columns"]:
        parts.append(f"Columns: {meta['columns']}")
    if meta["row_keys"]:
        parts.append(f"Row Keys: {meta['row_keys']}")

    base_key = "\n".join(parts)
    for s_line in str(meta["sample_rows"]).splitlines():
        candidate = f"{base_key}\n{s_line}"
        if len(candidate) <= max_chars:
            base_key = candidate
        else:
            break

    if len(base_key) > max_chars:
        base_key = base_key[: max(0, max_chars - 3)].rstrip() + "..."

    return base_key


def chunk_page(
    page_data: dict,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    table_records: list[dict] | None = None,
    md_splitter: MarkdownHeaderTextSplitter | None = None,
    recursive_splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Document]:
    """
    Chunk a single parsed wiki page dictionary into LangChain Documents.

    Expected `page_data` keys (from `parse_raw_html`):
      - page_id (int)
      - title (str)
      - revid (int)
      - content (str)
      - url (str)
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size}).")

    if not page_data or not page_data.get("content"):
        return []

    page_id = int(page_data["page_id"])
    title = str(page_data["title"])
    revid = int(page_data["revid"])
    url = str(page_data.get("url", ""))
    content = str(page_data["content"]).strip()

    if not content:
        return []

    if md_splitter is None or recursive_splitter is None:
        default_md_splitter, default_recursive_splitter = _create_splitters(
            chunk_size,
            chunk_overlap,
        )
        md_splitter = md_splitter or default_md_splitter
        recursive_splitter = recursive_splitter or default_recursive_splitter

    header_docs = _merge_infobox_sections(md_splitter.split_text(content), max_chars=chunk_size)
    # Tuple: (chunk_text, h_meta, is_table, table_id, table_meta, chunk_role)
    raw_chunks: list[tuple[str, dict[str, str], bool, str, dict[str, str | int] | None, str]] = []
    table_counter = 0

    for h_doc in header_docs:
        section_text = h_doc.page_content.strip()
        if not section_text:
            continue

        h_meta = {
            "h1": str(h_doc.metadata.get("h1", "")),
            "h2": str(h_doc.metadata.get("h2", "")),
            "h3": str(h_doc.metadata.get("h3", "")),
            "h4": str(h_doc.metadata.get("h4", "")),
        }
        context_prefix = _format_context_prefix(title, h_meta)

        if not section_text.startswith("#") and title.lower() not in section_text[:100].lower():
            section_text = f"# {title}\n\n{section_text}"

        section_path = _build_section_path(title, h_meta)
        section_header, body_without_header = _split_leading_headers(section_text)
        if not body_without_header:
            role = _classify_chunk_role(title, section_path, section_text)
            raw_chunks.append((section_text, h_meta, False, "", None, role))
            continue


        blocks = _split_blocks(body_without_header)
        header_overhead = len(context_prefix) + len(section_header) + 4
        blocks = _coalesce_text_blocks(blocks, header_overhead=header_overhead, max_chars=chunk_size)

        # Coalesce a 1-column stat/header card with the data table immediately following it
        coalesced_blocks: list[tuple[str, str]] = []
        i = 0
        while i < len(blocks):
            b_type, b_text = blocks[i]
            if (
                b_type == "table"
                and i + 1 < len(blocks)
                and blocks[i + 1][0] == "table"
                and len(b_text) <= 350
            ):
                first_row = b_text.splitlines()[0].strip()
                next_first_row = blocks[i + 1][1].splitlines()[0].strip()
                if _count_table_cols(first_row) == 1 and _count_table_cols(next_first_row) > 1:
                    combined_table = f"{b_text}\n\n{blocks[i + 1][1]}"
                    coalesced_blocks.append(("table", combined_table))
                    i += 2
                    continue
            coalesced_blocks.append((b_type, b_text))
            i += 1
        blocks = coalesced_blocks

        # Merge short pre-table / pre-list captions into the block header prefix
        merged_blocks: list[tuple[str, str, str, str]] = []
        pending_caption = ""
        for idx_b, (block_type, block_text) in enumerate(blocks):
            if block_type == "prose" and len(block_text) <= 120 and "\n" not in block_text:
                pending_caption = f"{pending_caption}\n{block_text}".strip() if pending_caption else block_text
                continue

            if (
                block_type == "prose"
                and idx_b + 1 < len(blocks)
                and blocks[idx_b + 1][0] == "list"
            ):
                trimmed_prose, trailing_caption = _extract_trailing_list_caption(block_text)
                if trailing_caption:
                    if trimmed_prose:
                        prose_header = (
                            f"{section_header}\n{pending_caption}".strip()
                            if pending_caption
                            else section_header
                        )
                        merged_blocks.append(("prose", trimmed_prose, prose_header, pending_caption))
                        pending_caption = trailing_caption
                    else:
                        pending_caption = (
                            f"{pending_caption}\n{trailing_caption}".strip()
                            if pending_caption
                            else trailing_caption
                        )
                    continue

            effective_header = (
                f"{section_header}\n{pending_caption}".strip()
                if pending_caption
                else section_header
            )
            merged_blocks.append((block_type, block_text, effective_header, pending_caption))
            pending_caption = ""

        if pending_caption:
            merged_blocks.append(("prose", pending_caption, section_header, ""))

        for block_type, block_text, effective_header, block_caption in merged_blocks:
            deepest_sec = (
                h_meta["h4"]
                or h_meta["h3"]
                or h_meta["h2"]
                or h_meta["h1"]
                or f"{title} - Overview"
            )
            effective_budget = max(250, chunk_size - len(context_prefix) - 1)
            is_converted_list = False

            if block_type == "list":
                full_list = (
                    f"{effective_header}\n\n{block_text}".strip()
                    if effective_header
                    else block_text
                )
                if len(full_list) <= effective_budget:
                    role = _classify_chunk_role(title, section_path, full_list)
                    raw_chunks.append((full_list, h_meta, False, "", None, role))
                    continue

                col_title = block_caption.splitlines()[-1].rstrip(":") if block_caption else deepest_sec
                block_text = _list_to_markdown_table(block_text, column_title=col_title)
                block_type = "table"
                is_converted_list = True

            if block_type == "table":
                full_table = (
                    f"{effective_header}\n\n{block_text}".strip()
                    if effective_header
                    else block_text
                )
                role = _classify_chunk_role(title, section_path, full_table)
                table_meta = _extract_table_metadata(
                    table_text=block_text,
                    block_caption=block_caption,
                    section_path=section_path,
                    chunk_role=role,
                    is_converted_list=is_converted_list,
                )
                if len(full_table) <= effective_budget:
                    raw_chunks.append((full_table, h_meta, False, "", table_meta, role))
                else:
                    table_counter += 1
                    table_id = f"{page_id}_{revid}_t{table_counter}"
                    if table_records is not None:
                        table_records.append(
                            {
                                "table_id": table_id,
                                "page_id": page_id,
                                "revid": revid,
                                "title": title,
                                "section": deepest_sec,
                                "section_path": section_path,
                                "chunk_role": role,
                                "table_kind": str(table_meta["table_kind"]),
                                "table_caption": str(table_meta["caption"]),
                                "table_columns": str(table_meta["columns"]),
                                "row_keys": str(table_meta["row_keys"]),
                                "row_count": int(table_meta["row_count"]),
                                "table_markdown": f"{context_prefix}\n{full_table}",
                            }
                        )
                    # Guarantee semantic key stays strictly shorter than full_table_md
                    key_budget = min(effective_budget, max(180, len(full_table) - 1))
                    semantic_key = _build_table_semantic_key(
                        table_text=block_text,
                        header_prefix=effective_header,
                        table_meta=table_meta,
                        max_chars=key_budget,
                    )
                    raw_chunks.append((semantic_key, h_meta, True, table_id, table_meta, role))
            else:
                full_prose = (
                    f"{effective_header}\n\n{block_text}".strip()
                    if effective_header
                    else block_text
                )
                if len(full_prose) <= effective_budget:
                    role = _classify_chunk_role(title, section_path, full_prose)
                    raw_chunks.append((full_prose, h_meta, False, "", None, role))
                    continue

                prose_slices = recursive_splitter.split_text(block_text)
                for p_slice in prose_slices:
                    cleaned_slice = p_slice.strip()
                    if not cleaned_slice:
                        continue
                    if effective_header and not cleaned_slice.startswith("#"):
                        cleaned_slice = f"{effective_header}\n{cleaned_slice}"
                    role = _classify_chunk_role(title, section_path, cleaned_slice)
                    raw_chunks.append((cleaned_slice, h_meta, False, "", None, role))


    total_chunks = len(raw_chunks)
    documents: list[Document] = []

    for idx, (chunk_text, h_meta, is_table, table_id, table_meta, chunk_role) in enumerate(raw_chunks):
        deepest_section = (
            h_meta["h4"]
            or h_meta["h3"]
            or h_meta["h2"]
            or h_meta["h1"]
            or f"{title} - Overview"
        )
        section_path = _build_section_path(title, h_meta)
        context_prefix = _format_context_prefix(title, h_meta)
        contextual_text = f"{context_prefix}\n{chunk_text}"
        metadata = {
            "chunk_id": f"{page_id}_{revid}_{idx}",
            "page_id": page_id,
            "title": title,
            "revid": revid,
            "url": url,
            "section": deepest_section,
            "section_path": section_path,
            "chunk_role": chunk_role,
            "h1": h_meta["h1"],
            "h2": h_meta["h2"],
            "h3": h_meta["h3"],
            "h4": h_meta["h4"],
            "is_table": is_table,
            "table_id": table_id,
            "has_table": table_meta is not None,
            "table_kind": str(table_meta["table_kind"]) if table_meta else "",
            "table_caption": str(table_meta["caption"]) if table_meta else "",
            "table_columns": str(table_meta["columns"]) if table_meta else "",
            "table_row_keys": str(table_meta["row_keys"]) if table_meta else "",
            "table_rows": int(table_meta["row_count"]) if table_meta else 0,
            "chunk_index": idx,
            "total_chunks": total_chunks,
        }
        documents.append(Document(page_content=contextual_text, metadata=metadata))

    return documents


def chunk_pages(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    table_records: list[dict] | None = None,
) -> list[Document]:
    """Batch-chunk a list of parsed page dictionaries into LangChain Documents."""
    all_documents: list[Document] = []
    md_splitter, recursive_splitter = _create_splitters(chunk_size, chunk_overlap)
    for page_data in pages:
        all_documents.extend(
            chunk_page(
                page_data,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                table_records=table_records,
                md_splitter=md_splitter,
                recursive_splitter=recursive_splitter,
            )
        )
    return all_documents


# === SMOKE TESTS & LOGGING ===
def run_chunk_smoke_tests(
    page_data: dict,
    docs: list[Document],
    logger: logging.Logger,
    chunk_size: int = CHUNK_SIZE,
    seen_chunk_ids: set[str] | None = None,
    table_lookup: dict[str, str] | None = None,
) -> list[str]:
    title = str(page_data.get("title", "UNKNOWN"))
    page_id = page_data.get("page_id", "UNKNOWN")
    source_content = str(page_data.get("content", ""))
    warnings: list[str] = []

    if not docs:
        if source_content.strip():
            warnings.append("EMPTY_CHUNK_LIST: parsed page produced 0 chunks")
        for w in warnings:
            logger.warning(f"[{title} | ID:{page_id}] {w}")
        return warnings

    total_docs = len(docs)
    total_chunk_non_ws = 0
    referenced_table_ids: set[str] = set()

    for idx, doc in enumerate(docs):
        text = doc.page_content
        meta = doc.metadata
        chunk_id = meta.get("chunk_id")

        # 1. Index & global ID checks
        if meta.get("chunk_index") != idx or meta.get("total_chunks") != total_docs:
            warnings.append(
                f"INVALID_CHUNK_INDEX (chunk {idx + 1}): "
                f"got index={meta.get('chunk_index')}, total={meta.get('total_chunks')}"
            )

        if seen_chunk_ids is not None and isinstance(chunk_id, str):
            if chunk_id in seen_chunk_ids:
                warnings.append(f"DUPLICATE_CHUNK_ID: '{chunk_id}'")
            else:
                seen_chunk_ids.add(chunk_id)

        # 2. ChromaDB primitive metadata validation
        for k, v in meta.items():
            if not isinstance(v, (str, int, float, bool)):
                warnings.append(
                    f"INVALID_METADATA_TYPE (chunk {idx + 1}, key='{k}'): {type(v).__name__}"
                )

        # 3. Empty or heading-only chunk detection
        non_header_lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.strip()
            and not re.match(r"^#{1,6}\s+", ln.strip())
            and not _CONTEXT_PREFIX_RE.match(ln.strip())
        ]
        if not non_header_lines:
            warnings.append(f"HEADER_ONLY_CHUNK (chunk {idx + 1}/{total_docs}): no body text")

        # 4. KV table metadata, hydration & semantic key checks
        is_table_flag = bool(meta.get("is_table"))
        raw_table_id = str(meta.get("table_id") or "")
        if is_table_flag != bool(raw_table_id):
            warnings.append(
                f"INCONSISTENT_TABLE_METADATA (chunk {idx + 1}/{total_docs}): "
                f"is_table={is_table_flag}, table_id='{raw_table_id}'"
            )

        is_offloaded_table = is_table_flag and bool(raw_table_id)
        full_table_md = ""
        if is_offloaded_table:
            referenced_table_ids.add(raw_table_id)
            if table_lookup is not None:
                full_table_md = table_lookup.get(raw_table_id, "")
                if not full_table_md:
                    warnings.append(
                        f"MISSING_KV_TABLE (chunk {idx + 1}/{total_docs}): table_id='{raw_table_id}'"
                    )
                elif len(text) >= len(full_table_md):
                    warnings.append(
                        f"UNCOMPRESSED_SEMANTIC_KEY (chunk {idx + 1}/{total_docs}): "
                        f"key_len={len(text)} >= full_table_len={len(full_table_md)}"
                    )

        validation_text = full_table_md if full_table_md else text

        # 5. Markdown table column consistency & separator presence (aligned with _split_blocks)
        tables = [
            blk_text.splitlines()
            for blk_type, blk_text in _split_blocks(validation_text)
            if blk_type == "table"
        ]

        for t_idx, table_lines in enumerate(tables, start=1):
            if len(table_lines) > 1 and not any(
                _TABLE_SEP_RE.match(ln.strip()) for ln in table_lines
            ):
                warnings.append(
                    f"TABLE_MISSING_SEPARATOR (chunk {idx + 1}/{total_docs}, table {t_idx}): "
                    f"table lacks header separator"
                )

            expected_cols = None
            for t_row in table_lines:
                cols = _count_table_cols(t_row)
                if expected_cols is None:
                    expected_cols = cols
                elif cols != expected_cols:
                    warnings.append(
                        f"BROKEN_MD_TABLE (chunk {idx + 1}/{total_docs}, table {t_idx}): "
                        f"expected {expected_cols} cols, got {cols}"
                    )
                    break

        # 6. Size bounds check (every embedded `page_content` must fit MiniLM's token window)
        if len(text) > chunk_size + 250:
            warnings.append(
                f"OVERSIZED_EMBED_CHUNK (chunk {idx + 1}/{total_docs}, len={len(text)} > {chunk_size + 250})"
            )

        total_chunk_non_ws += len(re.sub(r"\s+", "", validation_text))

    # 7. Orphaned KV store check
    if table_lookup:
        orphaned_ids = sorted(set(table_lookup.keys()) - referenced_table_ids)
        for orphan_id in orphaned_ids:
            warnings.append(f"ORPHANED_KV_TABLE: table_id='{orphan_id}' not referenced by any chunk")

    # 8. Content retention check (ensures splitting + KV table storage did not drop text)
    source_non_ws = len(re.sub(r"\s+", "", source_content))
    if source_non_ws > 0 and total_chunk_non_ws < int(source_non_ws * 0.85):
        warnings.append(
            f"CONTENT_LOSS: chunked non-ws chars ({total_chunk_non_ws}) < 85% of source ({source_non_ws})"
        )

    for warning in warnings:
        logger.warning(f"[{title} | ID:{page_id}] {warning}")

    return warnings


# === BATCH & INSPECTION ENTRYPOINTS ===
def get_batch_chunks(
    limit: int | None = None,
    db_path: str = DB_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    seed: int | None = None,
    persist_tables: bool = True,
) -> list[Document]:
    """
    Load all cached wiki pages from SQLite, parse, chunk, persist oversized tables
    into `table_store`, and run smoke tests across the corpus.
    """
    logger = logging.getLogger("chunk_smoke_tests")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    Path(CHUNK_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(CHUNK_LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(file_handler)
    print(f"[*] Streaming cached pages from {db_path} for batch chunking.\n")

    all_documents: list[Document] = []
    all_table_records: list[dict] = []
    chunked_page_ids: list[int] = []
    seen_chunk_ids: set[str] = set()
    pages_chunked = 0
    pages_skipped = 0
    pages_with_warnings = 0
    total_warnings = 0

    def consume_result(result) -> None:
        nonlocal pages_chunked, pages_skipped, pages_with_warnings, total_warnings
        if result is None:
            pages_skipped += 1
            return

        page_data, docs, page_tables = result
        page_table_lookup = {
            record["table_id"]: record["table_markdown"]
            for record in page_tables
        }
        warnings = run_chunk_smoke_tests(
            page_data=page_data,
            docs=docs,
            logger=logger,
            chunk_size=chunk_size,
            seen_chunk_ids=seen_chunk_ids,
            table_lookup=page_table_lookup,
        )

        pages_chunked += 1
        chunked_page_ids.append(int(page_data["page_id"]))
        all_documents.extend(docs)
        all_table_records.extend(page_tables)
        if warnings:
            pages_with_warnings += 1
            total_warnings += len(warnings)

    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        page_cursor = conn.execute(
            "SELECT page_id, title, revid, raw_html FROM pages ORDER BY page_id"
        )

        def valid_pages():
            for row in page_cursor:
                if not should_ignore_title(row["title"]) and not _is_meta_wiki_title(row["title"]):
                    yield dict(row)


        if seed is None:
            raw_pages = valid_pages()
            if limit is not None:
                raw_pages = (
                    list(raw_pages)[:limit]
                    if limit < 0
                    else islice(raw_pages, limit)
                )
        else:
            selected_pages = list(valid_pages())
            selected_titles = [page["title"] for page in selected_pages]
            rng = random.Random(seed)
            if limit is not None and limit < len(selected_titles):
                selected_titles = rng.sample(selected_titles, limit)
            else:
                rng.shuffle(selected_titles)
            pages_by_title = {page["title"]: page for page in selected_pages}
            raw_pages = (pages_by_title[title] for title in selected_titles)

        worker_count = os.cpu_count() or 1
        max_in_flight = min(worker_count * 2, 32)
        pending = deque()
        processed_count = 0

        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_initialize_chunk_worker,
            initargs=(chunk_size, chunk_overlap),
        ) as executor:
            for raw_page in raw_pages:
                pending.append(
                    executor.submit(
                        _chunk_raw_page,
                        raw_page,
                        chunk_size,
                        chunk_overlap,
                    )
                )
                if len(pending) < max_in_flight:
                    continue

                result = pending.popleft().result()
                processed_count += 1
                consume_result(result)

                if processed_count % 250 == 0:
                    print(f"[+] Processed {processed_count} pages...")

            while pending:
                result = pending.popleft().result()
                processed_count += 1
                consume_result(result)

                if processed_count % 250 == 0:
                    print(f"[+] Processed {processed_count} pages...")

    if persist_tables:
        save_table_kv_store(
            all_table_records,
            db_path=db_path,
            cleared_page_ids=chunked_page_ids,
        )

    all_lengths = [len(d.page_content) for d in all_documents]
    print("\n" + "=" * 80)
    print(
        f"CHUNK BATCH COMPLETE: {pages_chunked} pages chunked ({pages_skipped} skipped) "
        f"-> {len(all_documents)} total chunks ({len(all_table_records)} KV tables stored)."
    )
    if all_lengths:
        print(
            f"EMBED CHUNK CHAR STATS: Min: {min(all_lengths)} | "
            f"Avg: {sum(all_lengths) // len(all_lengths)} | Max: {max(all_lengths)}"
        )
    print(
        f"SMOKE AUDIT: {pages_with_warnings} pages with warnings ({total_warnings} total warnings). "
        f"Check '{CHUNK_LOG_PATH}' for details."
    )
    print("=" * 80)

    return all_documents


def inspect_page_chunks(
    title: str,
    db_path: str = DB_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    force_refresh: bool = False,
    show_parsed: bool = False,
) -> list[Document]:
    """Load, parse, chunk, and print all chunks (and any KV table previews) for a single wiki page."""
    page_data = get_single_page(title, db_path=db_path, force_refresh=force_refresh)
    if not page_data:
        print(f"[!] Could not load or parse page '{title}'.")
        return []

    page_tables: list[dict] = []
    docs = chunk_page(
        page_data,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        table_records=page_tables,
    )
    table_lookup = {r["table_id"]: r["table_markdown"] for r in page_tables}
    lengths = [len(d.page_content) for d in docs]

    print("=" * 80)
    print(f"PAGE: {page_data['title']} (ID: {page_data['page_id']} | RevID: {page_data['revid']})")
    print(f"URL : {page_data['url']}")
    if lengths:
        print(
            f"CHUNKS: {len(docs)} total ({len(page_tables)} KV tables) | Chars Min: {min(lengths)} | "
            f"Avg: {sum(lengths) // len(lengths)} | Max: {max(lengths)}"
        )
    print("=" * 80)

    if show_parsed:
        print("\n>>> PARSED MARKDOWN SOURCE <<<")
        print("-" * 40)
        print(page_data["content"])
        print("-" * 40)

    for doc in docs:
        idx = doc.metadata["chunk_index"]
        total = doc.metadata["total_chunks"]
        print(f"\n--- CHUNK {idx + 1}/{total} (embed_chars={len(doc.page_content)}) ---")
        print(f"Metadata: {doc.metadata}")
        print("-" * 40)
        print(doc.page_content)
        if doc.metadata.get("is_table") and doc.metadata.get("table_id") in table_lookup:
            full_md = table_lookup[doc.metadata["table_id"]]
            print(f"\n[KV STORE VALUE -> table_id='{doc.metadata['table_id']}', full_chars={len(full_md)}]")
            print(full_md[:400] + ("\n... [truncated preview]" if len(full_md) > 400 else ""))

    print("\n" + "=" * 80)
    return docs


def extract_logged_error_pages(log_path: str = CHUNK_LOG_PATH) -> dict[str, list[str]]:
    """
    Parse `potential_chunk_errors.log` and return an ordered mapping of
    `{page_title: [logged_warning_messages...]}`.
    """
    log_file = Path(log_path)
    if not log_file.exists():
        print(f"[!] Log file not found: {log_file.resolve()}")
        return {}

    line_pattern = re.compile(r"\|\s*WARNING\s*\|\s*\[(.+?)(?:\s*\|\s*ID:\d+)?\]\s*(.+)$")
    pages_with_errors: dict[str, list[str]] = {}

    for raw_line in log_file.read_text(encoding="utf-8").splitlines():
        match = line_pattern.search(raw_line)
        if not match:
            continue
        title = match.group(1).strip()
        detail = match.group(2).strip()
        pages_with_errors.setdefault(title, []).append(detail)

    return pages_with_errors


def inspect_logged_errors(
    log_path: str = CHUNK_LOG_PATH,
    db_path: str = DB_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    show_parsed: bool = True,
) -> None:
    """
    Iterate through every unique page recorded in `potential_chunk_errors.log`,
    displaying the logged warnings alongside the parsed Markdown and chunks.
    """
    error_map = extract_logged_error_pages(log_path=log_path)
    if not error_map:
        print(f"[*] No logged page errors found in '{log_path}'.")
        return

    print(f"[*] Found {len(error_map)} unique page(s) with logged warnings in '{log_path}'.\n")

    for idx, (title, logged_warnings) in enumerate(error_map.items(), start=1):
        print("#" * 80)
        print(f"ERROR PAGE {idx}/{len(error_map)}: {title}")
        for w in logged_warnings:
            print(f"  -> LOGGED WARNING: {w}")
        print("#" * 80)

        inspect_page_chunks(
            title=title,
            db_path=db_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_refresh=False,
            show_parsed=show_parsed,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk parsed Hypixel SkyBlock Wiki pages and audit chunk quality."
    )
    parser.add_argument(
        "title",
        nargs="*",
        help="Optional wiki page title to inspect individually (e.g. 'Golden Dragon Pet').",
    )
    parser.add_argument(
        "--errors",
        "--errors-only",
        action="store_true",
        dest="errors_only",
        help="Inspect only the pages recorded in potential_chunk_errors.log.",
    )
    parser.add_argument(
        "--log-path",
        default=CHUNK_LOG_PATH,
        help=f"Path to the chunk error log file (default: {CHUNK_LOG_PATH}).",
    )
    parser.add_argument(
        "--db-path",
        default=DB_PATH,
        help=f"Path to the SQLite cache database (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--no-parsed",
        action="store_true",
        help="Omit the raw parsed Markdown output when inspecting logged error pages.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional page limit when running full corpus batch mode.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.errors_only:
        inspect_logged_errors(
            log_path=args.log_path,
            db_path=args.db_path,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            show_parsed=not args.no_parsed,
        )
    elif args.title:
        page_to_inspect = " ".join(args.title).strip()
        inspect_page_chunks(
            title=page_to_inspect,
            db_path=args.db_path,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            force_refresh=False,
            show_parsed=False,
        )
    else:
        get_batch_chunks(
            limit=args.limit,
            db_path=args.db_path,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            persist_tables=True,
        )