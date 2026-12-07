"""
Author: RR
Python Version: 3.10.12
Purpose:
- Extract unique page_ids from potential_errors.log
- Fetch those cached pages from SQLite
- Run parse_raw_html and smoke tests directly against them
- Print full parsed output, line numbers, and Wiki URLs for visual inspection
"""
import logging
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypixel_sb_rag.ingest.scraper import DB_PATH, LOG_PATH, parse_raw_html, run_smoke_tests


def extract_page_ids_from_log(log_path=LOG_PATH):
    path = Path(log_path)
    if not path.exists():
        print(f"[!] Log file '{path}' not found.")
        return []

    content = path.read_text(encoding="utf-8")
    # Preserve first-seen order while deduplicating IDs logged as '| ID:12345 '
    seen = set()
    page_ids = []
    for match in re.finditer(r"\|\s*ID:(\d+)\b", content):
        pid = int(match.group(1))
        if pid not in seen:
            seen.add(pid)
            page_ids.append(pid)

    return page_ids


def get_cached_pages_by_ids(page_ids, db_path=DB_PATH):
    if not page_ids:
        return []

    placeholders = ",".join("?" for _ in page_ids)
    query = f"""
        SELECT page_id, title, revid, raw_html, cached_at
        FROM pages
        WHERE page_id IN ({placeholders})
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, page_ids).fetchall()

    # Preserve the exact order from potential_errors.log
    by_id = {row["page_id"]: dict(row) for row in rows}
    return [by_id[pid] for pid in page_ids if pid in by_id]


def inspect_pages(page_ids, db_path=DB_PATH, show_line_numbers=True):
    if not page_ids:
        print("[*] No page IDs found in potential_errors.log to inspect.")
        return

    # Null logger so running this debug script does not overwrite potential_errors.log
    null_logger = logging.getLogger("debug_inspector")
    null_logger.addHandler(logging.NullHandler())

    raw_pages = get_cached_pages_by_ids(page_ids, db_path=db_path)
    found_ids = {p["page_id"] for p in raw_pages}
    missing_ids = [pid for pid in page_ids if pid not in found_ids]

    if missing_ids:
        print(f"[!] Page IDs not found in '{db_path}': {missing_ids}\n")

    for idx, raw_page in enumerate(raw_pages, start=1):
        parsed = parse_raw_html(raw_page)

        print("\n" + "=" * 100)
        if not parsed:
            print(
                f"PAGE {idx}/{len(raw_pages)}: {raw_page['title']} "
                f"(ID: {raw_page['page_id']} | RevID: {raw_page['revid']}) -> PARSED TO 0 CHARS (None)"
            )
            print("=" * 100 + "\n")
            continue

        warnings = run_smoke_tests(parsed, null_logger)

        print(
            f"PAGE {idx}/{len(raw_pages)}: {parsed['title']} "
            f"(ID: {parsed['page_id']} | RevID: {parsed['revid']} | Chars: {len(parsed['content'])})\n"
            f"Wiki URL : {parsed['url']}\n"
            f"API URL  : {parsed['api_url']}"
        )
        print("-" * 100)
        if warnings:
            print("TRIGGERED WARNINGS:")
            for w in warnings:
                print(f"  [!] {w}")
        else:
            print("TRIGGERED WARNINGS: None (PASS)")
        print("=" * 100 + "\n")

        if show_line_numbers:
            for line_no, line in enumerate(parsed["content"].splitlines(), start=1):
                print(f"{line_no:03d} | {line}")
        else:
            print(parsed["content"])

        print("\n" + "-" * 100 + "\n")


if __name__ == "__main__":
    target_ids = extract_page_ids_from_log()
    inspect_pages(target_ids)