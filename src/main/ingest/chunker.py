"""
Author: RR
Python Version: 3.10.12
Purpose:
- Take parsed wiki page and chunk it
- Chunk by markdown headers to preserve section hierarchy
- Keep infoboxes and Markdown tables intact where possible, and repeat headers when splitting oversized tables
- Return LangChain Document chunks with ChromaDB-ready metadata
"""
import argparse
import logging
import re
import sqlite3
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from scraper import (
    DB_PATH,
    get_all_db_titles,
    get_cached_page,
    get_single_page,
    parse_raw_html,
    should_ignore_title,
)

CHUNK_LOG_PATH = "potential_chunk_errors.log"


HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
]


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


def _is_table_banner_row(row: str) -> bool:
    """Return True if a Markdown table row has content only in its first column."""
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    return len(cells) > 1 and bool(cells[0]) and all(c == "" for c in cells[1:])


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


def _split_blocks(section_text: str) -> list[tuple[str, str]]:
    """
    Separate a section into ordered ('prose', text) and ('table', text) blocks
    so Markdown tables can be split row-by-row with repeated column headers.
    """
    blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_type: str | None = None

    for line in section_text.splitlines():
        stripped = line.strip()
        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        line_type = "table" if is_table_line else "prose"

        if current_type is None:
            current_type = line_type
            current_lines.append(line)
        elif line_type == current_type:
            current_lines.append(line)
        else:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                blocks.append((current_type, block_text))
            current_type = line_type
            current_lines = [line]

    if current_lines:
        block_text = "\n".join(current_lines).strip()
        if block_text:
            blocks.append((current_type or "prose", block_text))

    return blocks


def _split_markdown_table(
    table_text: str,
    header_prefix: str,
    max_table_size: int | None,
    fallback_splitter: RecursiveCharacterTextSplitter,
) -> list[str]:
    """
    Keep tables intact up to `max_table_size`. When a table exceeds `max_table_size`,
    split along row boundaries while repeating multi-row table headers and keeping
    sub-banner rows attached to the data row beneath them.
    """
    rows = [r.strip() for r in table_text.splitlines() if r.strip()]
    full_table = f"{header_prefix}\n\n{table_text}".strip() if header_prefix else table_text

    if max_table_size is None or len(full_table) <= max_table_size:
        return [full_table]

    if len(rows) <= 2:
        return fallback_splitter.split_text(full_table)

    # Capture table header (including a secondary column-header row beneath a banner row)
    has_separator = bool(re.match(r"^\|[\s:\-\|]+\|$", rows[1]))
    header_end = 2 if has_separator else 1
    if (
        has_separator
        and len(rows) > 3
        and _is_table_banner_row(rows[0])
        and not _is_table_banner_row(rows[2])
    ):
        header_end = 3

    table_header = "\n".join(rows[:header_end])
    data_rows = rows[header_end:]

    # Group sub-banner rows (e.g. `| Leveling Bonuses | |`) with the row immediately below them
    row_units: list[str] = []
    idx = 0
    while idx < len(data_rows):
        if _is_table_banner_row(data_rows[idx]) and idx + 1 < len(data_rows):
            row_units.append(f"{data_rows[idx]}\n{data_rows[idx + 1]}")
            idx += 2
        else:
            row_units.append(data_rows[idx])
            idx += 1

    prefix_parts = [p for p in (header_prefix, table_header) if p]
    base_prefix = "\n\n".join(prefix_parts) if len(prefix_parts) == 2 else prefix_parts[0]

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = len(base_prefix)

    for unit in row_units:
        candidate_len = current_len + 1 + len(unit)
        if current_units and candidate_len > max_table_size:
            chunks.append(f"{base_prefix}\n" + "\n".join(current_units))
            current_units = [unit]
            current_len = len(base_prefix) + 1 + len(unit)
        else:
            current_units.append(unit)
            current_len = candidate_len

    if current_units:
        chunks.append(f"{base_prefix}\n" + "\n".join(current_units))

    final_chunks: list[str] = []
    for chunk in chunks:
        if len(chunk) > max_table_size:
            final_chunks.extend(fallback_splitter.split_text(chunk))
        else:
            final_chunks.append(chunk)

    return final_chunks


def chunk_page(
    page_data: dict,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_table_size: int | None = None,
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

    header_docs = _merge_infobox_sections(md_splitter.split_text(content), max_chars=chunk_size)
    raw_chunks: list[tuple[str, dict[str, str]]] = []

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

        if not section_text.startswith("#") and title.lower() not in section_text[:100].lower():
            section_text = f"# {title}\n\n{section_text}"

        section_header, body_without_header = _split_leading_headers(section_text)
        if not body_without_header:
            raw_chunks.append((section_text, h_meta))
            continue

        blocks = _split_blocks(body_without_header)

        # Merge short pre-table captions (e.g. "Golden Dragon Pet") into the table header prefix
        merged_blocks: list[tuple[str, str, str]] = []
        pending_caption = ""
        for block_type, block_text in blocks:
            if block_type == "prose" and len(block_text) <= 120 and "\n" not in block_text:
                pending_caption = f"{pending_caption}\n{block_text}".strip() if pending_caption else block_text
            else:
                effective_header = (
                    f"{section_header}\n{pending_caption}".strip()
                    if pending_caption
                    else section_header
                )
                merged_blocks.append((block_type, block_text, effective_header))
                pending_caption = ""

        if pending_caption:
            merged_blocks.append(("prose", pending_caption, section_header))

        # Keep single-block sections intact up to max_table_size (for tables) or chunk_size (for prose)
        if len(merged_blocks) == 1:
            single_type, single_body, single_header = merged_blocks[0]
            full_single = f"{single_header}\n\n{single_body}".strip() if single_header else single_body
            if single_type == "table":
                if max_table_size is None or len(full_single) <= max_table_size:
                    raw_chunks.append((full_single, h_meta))
                    continue
            elif len(full_single) <= chunk_size:
                raw_chunks.append((full_single, h_meta))
                continue

        for block_type, block_text, effective_header in merged_blocks:
            if block_type == "table":
                table_slices = _split_markdown_table(
                    table_text=block_text,
                    header_prefix=effective_header,
                    max_table_size=max_table_size,
                    fallback_splitter=recursive_splitter,
                )
                for t_slice in table_slices:
                    raw_chunks.append((t_slice.strip(), h_meta))
            else:
                prose_slices = recursive_splitter.split_text(block_text)
                for p_slice in prose_slices:
                    cleaned_slice = p_slice.strip()
                    if not cleaned_slice:
                        continue
                    if effective_header and not cleaned_slice.startswith("#"):
                        cleaned_slice = f"{effective_header}\n{cleaned_slice}"
                    raw_chunks.append((cleaned_slice, h_meta))

    total_chunks = len(raw_chunks)
    documents: list[Document] = []

    for idx, (chunk_text, h_meta) in enumerate(raw_chunks):
        deepest_section = (
            h_meta["h4"]
            or h_meta["h3"]
            or h_meta["h2"]
            or h_meta["h1"]
            or f"{title} - Overview"
        )
        metadata = {
            "chunk_id": f"{page_id}_{revid}_{idx}",
            "page_id": page_id,
            "title": title,
            "revid": revid,
            "url": url,
            "section": deepest_section,
            "h1": h_meta["h1"],
            "h2": h_meta["h2"],
            "h3": h_meta["h3"],
            "h4": h_meta["h4"],
            "chunk_index": idx,
            "total_chunks": total_chunks,
        }
        documents.append(Document(page_content=chunk_text, metadata=metadata))

    return documents


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_table_size: int | None = None,
) -> list[Document]:
    """Batch-chunk a list of parsed page dictionaries into LangChain Documents."""
    all_documents: list[Document] = []
    for page_data in pages:
        all_documents.extend(
            chunk_page(
                page_data,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_table_size=max_table_size,
            )
        )
    return all_documents


# === SMOKE TESTS & LOGGING ===
def setup_chunk_error_logger(log_path: str = CHUNK_LOG_PATH) -> logging.Logger:
    logger = logging.getLogger("chunk_smoke_tests")
    logger.setLevel(logging.WARNING)
    if not logger.handlers:
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_chunk_smoke_tests(
    page_data: dict,
    docs: list[Document],
    logger: logging.Logger,
    chunk_size: int = 1000,
    max_table_size: int | None = None,
    seen_chunk_ids: set[str] | None = None,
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
            if ln.strip() and not re.match(r"^#{1,6}\s+", ln.strip())
        ]
        if not non_header_lines:
            warnings.append(f"HEADER_ONLY_CHUNK (chunk {idx + 1}/{total_docs}): no body text")

        # 4. Markdown table column consistency & separator presence (evaluated per contiguous table)
        tables: list[list[str]] = []
        current_table: list[str] = []
        for ln in text.splitlines():
            stripped = ln.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                current_table.append(stripped)
            elif current_table:
                tables.append(current_table)
                current_table = []
        if current_table:
            tables.append(current_table)

        has_table = bool(tables)
        for t_idx, table_lines in enumerate(tables, start=1):
            if len(table_lines) > 1 and not any(
                re.match(r"^\|[\s:\-\|]+\|$", ln) for ln in table_lines
            ):
                warnings.append(
                    f"TABLE_MISSING_SEPARATOR (chunk {idx + 1}/{total_docs}, table {t_idx}): table lacks header separator"
                )

            expected_cols = None
            for t_row in table_lines:
                unescaped = re.sub(r"\\\|", "", t_row)
                cols = unescaped.count("|") - 1
                if expected_cols is None:
                    expected_cols = cols
                elif cols != expected_cols:
                    warnings.append(
                        f"BROKEN_MD_TABLE (chunk {idx + 1}/{total_docs}, table {t_idx}): expected {expected_cols} cols, got {cols}"
                    )
                    break

        # 5. Size bounds check
        if has_table:
            if max_table_size is not None and len(text) > max_table_size + 250:
                warnings.append(
                    f"OVERSIZED_TABLE_CHUNK (chunk {idx + 1}/{total_docs}, len={len(text)} > {max_table_size + 250})"
                )
        elif len(text) > chunk_size + 250:
            warnings.append(
                f"OVERSIZED_PROSE_CHUNK (chunk {idx + 1}/{total_docs}, len={len(text)} > {chunk_size + 250})"
            )

        total_chunk_non_ws += len(re.sub(r"\s+", "", text))

    # 6. Content retention check (ensures splitting did not drop text)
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
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_table_size: int | None = None,
    seed: int | None = None,
) -> list[Document]:
    """
    Load all cached wiki pages from SQLite, parse, chunk, and run smoke tests
    across the corpus, logging any anomalies to `CHUNK_LOG_PATH`.
    """
    logger = setup_chunk_error_logger()
    titles = get_all_db_titles(db_path=db_path, limit=limit, seed=seed)
    print(f"[*] Loaded {len(titles)} titles directly from {db_path} for batch chunking.\n")

    all_documents: list[Document] = []
    seen_chunk_ids: set[str] = set()
    pages_chunked = 0
    pages_skipped = 0
    pages_with_warnings = 0
    total_warnings = 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for idx, title in enumerate(titles, start=1):
            if should_ignore_title(title):
                pages_skipped += 1
                continue

            raw_page = get_cached_page(title, db_path=db_path, conn=conn)
            if not raw_page:
                logger.warning(f"[{title}] CACHE_MISS")
                pages_skipped += 1
                continue

            page_data = parse_raw_html(raw_page)
            if not page_data:
                pages_skipped += 1
                continue

            docs = chunk_page(
                page_data,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_table_size=max_table_size,
            )
            warnings = run_chunk_smoke_tests(
                page_data=page_data,
                docs=docs,
                logger=logger,
                chunk_size=chunk_size,
                max_table_size=max_table_size,
                seen_chunk_ids=seen_chunk_ids,
            )

            pages_chunked += 1
            all_documents.extend(docs)

            if warnings:
                pages_with_warnings += 1
                total_warnings += len(warnings)

            lengths = [len(d.page_content) for d in docs]
            len_summary = f"{min(lengths)}..{max(lengths)}" if lengths else "0"
            status = f"WARN ({len(warnings)} issues logged)" if warnings else "PASS"
            print(
                f"[+] ({idx}/{len(titles)}) {page_data['title']} "
                f"| Chunks: {len(docs)} (chars: {len_summary}) | Smoke Test: {status}"
            )

    all_lengths = [len(d.page_content) for d in all_documents]
    print("\n" + "=" * 80)
    print(
        f"CHUNK BATCH COMPLETE: {pages_chunked} pages chunked ({pages_skipped} skipped) "
        f"-> {len(all_documents)} total chunks."
    )
    if all_lengths:
        print(
            f"CHUNK CHAR STATS: Min: {min(all_lengths)} | "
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
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_table_size: int | None = None,
    force_refresh: bool = False,
    show_parsed: bool = False,
) -> list[Document]:
    """Load, parse, chunk, and print all chunks for a single wiki page."""
    page_data = get_single_page(title, db_path=db_path, force_refresh=force_refresh)
    if not page_data:
        print(f"[!] Could not load or parse page '{title}'.")
        return []

    docs = chunk_page(
        page_data,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_table_size=max_table_size,
    )
    lengths = [len(d.page_content) for d in docs]

    print("=" * 80)
    print(f"PAGE: {page_data['title']} (ID: {page_data['page_id']} | RevID: {page_data['revid']})")
    print(f"URL : {page_data['url']}")
    if lengths:
        print(
            f"CHUNKS: {len(docs)} total | Chars Min: {min(lengths)} | "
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
        print(f"\n--- CHUNK {idx + 1}/{total} (chars={len(doc.page_content)}) ---")
        print(f"Metadata: {doc.metadata}")
        print("-" * 40)
        print(doc.page_content)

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
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_table_size: int | None = None,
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
            max_table_size=max_table_size,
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
            chunk_size=1000,
            chunk_overlap=150,
            max_table_size=None,
            show_parsed=not args.no_parsed,
        )
    elif args.title:
        page_to_inspect = " ".join(args.title).strip()
        inspect_page_chunks(
            title=page_to_inspect,
            db_path=args.db_path,
            chunk_size=1000,
            chunk_overlap=150,
            max_table_size=None,
            force_refresh=False,
            show_parsed=False,
        )
    else:
        get_batch_chunks(
            limit=args.limit,
            db_path=args.db_path,
            chunk_size=1000,
            chunk_overlap=150,
            max_table_size=None,
        )