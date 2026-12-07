import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypixel_sb_rag.config import DB_PATH


def inspect_cache(db_path=DB_PATH, preview_title=None):
    if not os.path.exists(db_path):
        print(f"[!] Database not found at '{db_path}'")
        return

    # Connect in read-only URI mode to prevent accidental edits
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row

        # 1. Inspect tables & schema
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ).fetchall()
        print("=== Schema ===")
        for t in tables:
            print(t["sql"], "\n")

        # 2. Summary stats (row count & approximate HTML storage size)
        stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total_pages,
                COALESCE(SUM(LENGTH(raw_html)), 0) AS total_chars
            FROM pages
            """
        ).fetchone()
        print(f"=== Stats ===")
        print(f"Total cached pages : {stats['total_pages']}")
        print(f"Total HTML size    : {stats['total_chars'] / 1024:.2f} KB\n")

        # 3. List all cached rows without dumping massive raw_html strings
        rows = conn.execute(
            """
            SELECT
                page_id,
                title,
                revid,
                LENGTH(raw_html) AS html_len,
                cached_at
            FROM pages
            ORDER BY cached_at DESC
            """
        ).fetchall()

        print("=== Cached Pages ===")
        for r in rows:
            print(
                f"ID: {r['page_id']:<7} | Rev: {r['revid']:<8} | "
                f"Size: {r['html_len']:>7} chars | Cached: {r['cached_at']} | Title: {r['title']}"
            )

        # 4. Optional: peek at the raw HTML snippet of a specific page
        if preview_title:
            row = conn.execute(
                "SELECT title, raw_html FROM pages WHERE title LIKE ?",
                (f"%{preview_title}%",),
            ).fetchone()
            if row:
                print(f"\n=== Raw HTML Preview: {row['title']} ===")
                print(row["raw_html"])
            else:
                print(f"\n[!] No cached page matching '{preview_title}'")


if __name__ == "__main__":
    # Run overview, and optionally preview a specific page's raw HTML
    inspect_cache(preview_title="Hyperion")