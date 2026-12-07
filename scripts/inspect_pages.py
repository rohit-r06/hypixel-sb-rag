"""
Author: RR
Python Version: 3.10.12
Purpose:
- Inspect specific wiki pages by title (fetches from cache or API) or by cached page_id
- Run parse_raw_html and smoke tests directly against them without overwriting potential_errors.log
- Print full parsed Markdown output with line numbers and URLs
"""
import argparse
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypixel_sb_rag.ingest.scraper import (
    DB_PATH,
    fetch_raw_page,
    parse_raw_html,
    run_smoke_tests,
)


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

    by_id = {row["page_id"]: dict(row) for row in rows}
    missing = [pid for pid in page_ids if pid not in by_id]
    if missing:
        print(f"[!] Page IDs not found in '{db_path}': {missing}")

    return [by_id[pid] for pid in page_ids if pid in by_id]


def print_parsed_page(raw_page, idx, total, logger, show_line_numbers=True):
    parsed = parse_raw_html(raw_page)

    print("\n" + "=" * 100)
    if not parsed:
        print(
            f"PAGE {idx}/{total}: {raw_page['title']} "
            f"(ID: {raw_page['page_id']} | RevID: {raw_page['revid']}) -> SKIPPED (None / < 150 chars)"
        )
        print("=" * 100 + "\n")
        return

    warnings = run_smoke_tests(parsed, logger)

    print(
        f"PAGE {idx}/{total}: {parsed['title']} "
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


def inspect(titles=None, page_ids=None, db_path=DB_PATH, force_refresh=False, show_line_numbers=True):
    null_logger = logging.getLogger("manual_page_inspector")
    null_logger.addHandler(logging.NullHandler())

    raw_pages = []

    if titles:
        for title in titles:
            raw_page = fetch_raw_page(title, db_path=db_path, force_refresh=force_refresh)
            if raw_page:
                raw_pages.append(raw_page)

    if page_ids:
        raw_pages.extend(get_cached_pages_by_ids(page_ids, db_path=db_path))

    if not raw_pages:
        print("[*] No valid pages found to inspect.")
        return

    for idx, raw_page in enumerate(raw_pages, start=1):
        print_parsed_page(
            raw_page,
            idx=idx,
            total=len(raw_pages),
            logger=null_logger,
            show_line_numbers=show_line_numbers,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect parsed Hypixel SkyBlock Wiki pages.")
    parser.add_argument(
        "titles",
        nargs="*",
        help="Wiki page titles to inspect (e.g. 'Amber-Polished Drill Engine' 'Ammonite Pet')",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        help="Cached SQLite page IDs to inspect (e.g. --ids 82483 82625)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass SQLite cache and re-fetch fresh HTML from the MediaWiki API",
    )
    parser.add_argument(
        "--no-lines",
        action="store_true",
        help="Print clean Markdown without line numbers",
    )

    args = parser.parse_args()

    # Default fallback list if run directly without CLI arguments
    if not args.titles and not args.ids:
        inspect(titles=["Amber-Polished Drill Engine", "Ammonite Pet"])
    else:
        inspect(
            titles=args.titles,
            page_ids=args.ids,
            force_refresh=args.refresh,
            show_line_numbers=not args.no_lines,
        )