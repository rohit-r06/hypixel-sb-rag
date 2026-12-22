"""
Author: RR
Python Version: 3.10.12
Purpose:
- Ingest SkyBlock data through the MediaWiki API with redirect resolution
- Synchronise local SQLite cache against live MediaWiki revision IDs and prune stale/deleted pages
- Extract a 1-hop internal wiki link graph (`page_links`) alongside cleaned Markdown content
"""

import logging
import random
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, unquote, urlencode

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bs4 import BeautifulSoup, NavigableString, Tag
from curl_cffi import requests

from hypixel_sb_rag.config import DB_PATH, ERROR_LOG_PATH

API_URL = "https://hypixelskyblock.minecraft.wiki/api.php"
LOG_PATH = ERROR_LOG_PATH
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

_EXCLUDED_LINK_NAMESPACES = (
    "file:",
    "category:",
    "special:",
    "template:",
    "template_talk:",
    "user:",
    "user_talk:",
    "talk:",
    "mediawiki:",
    "module:",
    "help:",
    "forum:",
    "hypixel_skyblock_wiki:",
)


# === DATABASE LEVEL ===
def _connect_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with _connect_db(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pages (
                page_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                revid INTEGER NOT NULL,
                raw_html TEXT NOT NULL,
                cached_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_pages_title ON pages (title)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS page_links (
                from_page_id INTEGER NOT NULL,
                from_title TEXT NOT NULL,
                to_title TEXT NOT NULL,
                section TEXT NOT NULL DEFAULT '',
                anchor_text TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (from_page_id, to_title, section),
                FOREIGN KEY (from_page_id) REFERENCES pages(page_id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_page_links_from_title ON page_links (from_title)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_page_links_to_title ON page_links (to_title)
        """)


def get_cached_page(title, db_path=DB_PATH, conn=None):
    normalised_title = title.replace("_", " ")
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)
        conn.row_factory = sqlite3.Row

    try:
        row = conn.execute(
            """
            SELECT page_id, title, revid, raw_html, cached_at
            FROM pages
            WHERE title = ? OR title = ?
            """,
            (title, normalised_title),
        ).fetchone()
        return dict(row) if row else None
    finally:
        if owns_conn:
            conn.close()


def get_all_db_titles(db_path=DB_PATH, limit=None, seed=None):
    init_db(db_path)
    with _connect_db(db_path) as conn:
        rows = conn.execute("SELECT title FROM pages ORDER BY page_id").fetchall()
    titles = [r[0] for r in rows if not should_ignore_title(r[0])]

    if seed is not None:
        rng = random.Random(seed)
        if limit is not None and limit < len(titles):
            return rng.sample(titles, limit)
        rng.shuffle(titles)
    elif limit is not None:
        return titles[:limit]

    return titles


_INTERNAL_WIKI_PREFIX_RE = re.compile(
    r"^(?:https?://hypixelskyblock\.minecraft\.wiki)?/(?:w|wiki)/",
    re.IGNORECASE,
)


def save_raw_page(page_id, title, revid, raw_html, db_path=DB_PATH, conn=None):
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)

    try:
        # Remove any stale row that previously held this canonical title under a different page_id
        conn.execute(
            "DELETE FROM pages WHERE title = ? AND page_id != ?",
            (title, page_id),
        )
        conn.execute(
            """
            INSERT INTO pages (page_id, title, revid, raw_html, cached_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(page_id) DO UPDATE SET
                title = excluded.title,
                revid = excluded.revid,
                raw_html = excluded.raw_html,
                cached_at = CURRENT_TIMESTAMP
            """,
            (page_id, title, revid, raw_html),
        )
        if owns_conn:
            conn.commit()
    finally:
        if owns_conn:
            conn.close()


def save_page_links(from_page_id, from_title, links, db_path=DB_PATH, conn=None):
    """Replace all 1-hop outbound links for `from_page_id` with freshly parsed edges."""
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)

    try:
        conn.execute("DELETE FROM page_links WHERE from_page_id = ?", (from_page_id,))
        if links:
            conn.executemany(
                """
                INSERT OR IGNORE INTO page_links (
                    from_page_id, from_title, to_title, section, anchor_text
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        from_page_id,
                        from_title,
                        edge["to_title"],
                        edge.get("section", ""),
                        edge.get("anchor_text", ""),
                    )
                    for edge in links
                ],
            )
        if owns_conn:
            conn.commit()
    finally:
        if owns_conn:
            conn.close()


def get_outgoing_links(title, db_path=DB_PATH, conn=None):
    """Return deduplicated 1-hop outbound links from `title` for graph-guided retrieval."""
    normalised_title = title.replace("_", " ")
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)
        conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT to_title, section, anchor_text
            FROM page_links
            WHERE from_title = ? COLLATE NOCASE
            """,
            (normalised_title,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if owns_conn:
            conn.close()


def get_incoming_links(title, db_path=DB_PATH, conn=None):
    """Return pages that link to `title` (useful for reverse 1-hop context lookup)."""
    normalised_title = title.replace("_", " ")
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)
        conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT from_title, section, anchor_text
            FROM page_links
            WHERE to_title = ? COLLATE NOCASE
            """,
            (normalised_title,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if owns_conn:
            conn.close()


def delete_stale_pages(stale_page_ids, db_path=DB_PATH, conn=None):
    """Remove obsolete pages and their cascaded `page_links` rows from SQLite."""
    ids = list({int(pid) for pid in stale_page_ids})
    if not ids:
        return 0

    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)

    try:
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM page_links WHERE from_page_id IN ({placeholders})", ids)
        cursor = conn.execute(f"DELETE FROM pages WHERE page_id IN ({placeholders})", ids)
        if owns_conn:
            conn.commit()
        return cursor.rowcount
    finally:
        if owns_conn:
            conn.close()


def _delete_stale_redirect_title(requested_title, resolved_page_id, db_path=DB_PATH, conn=None):
    """If `requested_title` redirected to a new canonical page, purge any old row under `requested_title`."""
    normalised = requested_title.replace("_", " ").strip()
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = _connect_db(db_path)

    try:
        stale_rows = conn.execute(
            """
            SELECT page_id FROM pages
            WHERE (title = ? OR title = ?) AND page_id != ?
            """,
            (requested_title, normalised, resolved_page_id),
        ).fetchall()
        stale_ids = [r[0] for r in stale_rows]
        if stale_ids:
            delete_stale_pages(stale_ids, db_path=db_path, conn=conn)
            print(f"[~] Pruned {len(stale_ids)} obsolete redirect page(s) for '{normalised}'")
        if owns_conn:
            conn.commit()
    finally:
        if owns_conn:
            conn.close()


def fetch_raw_page(
    title,
    db_path=DB_PATH,
    force_refresh=False,
    session=None,
    return_cache_flag=False,
    conn=None,
):
    if not force_refresh:
        cached = get_cached_page(title, db_path=db_path, conn=conn)
        if cached:
            print(f"[*] Loaded '{cached['title']}' (revid: {cached['revid']}) from {db_path}")
            return (cached, True) if return_cache_flag else cached

    if session is None:
        session = requests.Session(impersonate="chrome120")
        session.headers.update(HEADERS)

    # Resolve redirects on the MediaWiki server so renamed pages map to their canonical title/pageid
    params = {
        "action": "parse",
        "page": title,
        "prop": "text|revid|pageid",
        "redirects": 1,
        "format": "json",
    }

    response = _api_get_with_backoff(session, params)

    if response.status_code != 200:
        print(f"[!] Parse HTTP Error {response.status_code} at URL: {response.url}")
        print(f"[!] Response content:\n{response.text[:500]}")
        return (None, False) if return_cache_flag else None

    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        print(f"[!] Failed to decode JSON for page '{title}'.")
        print(f"[!] Server response preview:\n{response.text[:500]}")
        return (None, False) if return_cache_flag else None

    if "error" in data:
        error_code = data["error"].get("code", "")
        print(f"[!] API Error ({error_code}) for '{title}': {data['error'].get('info')}")
        # If the page no longer exists on the wiki, purge any stale cached copy
        if error_code in ("missingtitle", "nosuchpageid"):
            cached_stale = get_cached_page(title, db_path=db_path, conn=conn)
            if cached_stale:
                delete_stale_pages([cached_stale["page_id"]], db_path=db_path, conn=conn)
                print(f"[~] Removed deleted wiki page '{cached_stale['title']}' from cache")
        return (None, False) if return_cache_flag else None

    parse_info = data["parse"]
    page_id = parse_info["pageid"]
    page_title = parse_info["title"]
    revid = parse_info["revid"]
    raw_html = parse_info["text"]["*"]

    # Clean up any stale entry if `title` redirected to a renamed page
    if title.replace("_", " ").strip().lower() != page_title.lower():
        _delete_stale_redirect_title(title, page_id, db_path=db_path, conn=conn)

    save_raw_page(page_id, page_title, revid, raw_html, db_path=db_path, conn=conn)
    print(f"[*] Cached '{page_title}' (revid: {revid}) to {db_path}")

    page_dict = {
        "page_id": page_id,
        "title": page_title,
        "revid": revid,
        "raw_html": raw_html,
    }
    return (page_dict, False) if return_cache_flag else page_dict


# === LINK GRAPH & TEXT HELPERS ===
def _extract_wiki_links(soup, page_title):
    """
    Extract clean, deduplicated 1-hop internal wiki links from the cleaned DOM
    (after navboxes, footers, and unwanted sections have been removed).
    """
    edges = []
    seen = set()
    page_title_lower = page_title.strip().lower()

    for anchor in soup.find_all("a", href=True):
        classes = set(anchor.get("class") or [])
        if classes & {"new", "external", "mw-selflink"}:
            continue

        href = anchor.get("href", "").strip()
        match = _INTERNAL_WIKI_PREFIX_RE.match(href)
        if not match:
            continue

        slug = href[match.end():].split("#", 1)[0].split("?", 1)[0].strip()
        if not slug:
            continue

        decoded_title = unquote(slug).replace("_", " ").strip()
        decoded_lower = decoded_title.lower()

        if not decoded_title or decoded_lower == page_title_lower:
            continue
        if any(decoded_lower.startswith(ns) for ns in _EXCLUDED_LINK_NAMESPACES):
            continue
        if should_ignore_title(decoded_title):
            continue

        if anchor.find_parent(class_=["portable-infobox", "infobox", "info-wrapper", "item-box"]):
            section_ctx = "Infobox Summary"
        else:
            prev_h = anchor.find_previous(["h2", "h3", "h4", "h5"])
            if prev_h:
                h_text = " ".join(prev_h.get_text().split())
                section_ctx = f"{page_title} - {h_text}" if h_text else page_title
            else:
                section_ctx = page_title

        key = (decoded_lower, section_ctx.lower())
        if key in seen:
            continue
        seen.add(key)

        anchor_text = " ".join(anchor.get_text().split())
        edges.append(
            {
                "to_title": decoded_title,
                "section": section_ctx,
                "anchor_text": anchor_text[:120],
            }
        )

    return edges


def _split_long_prose(text, max_len=550):
    """
    Split dense prose blocks exceeding `max_len` characters at sentence boundaries
    so long walls of text (such as strategy paragraphs) become distinct, readable pieces.
    """
    if len(text) <= max_len:
        return [text]

    protected = re.sub(
        r"\b(e\.g|i\.e|eg|ie|etc|vs|Mr|Mrs|Ms|Dr|St|Lvl)\.",
        lambda m: f"{m.group(1)}<DOT>",
        text,
        flags=re.IGNORECASE,
    )

    sentences = [
        s.replace("<DOT>", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9•])", protected)
        if s.strip()
    ]

    if len(sentences) <= 1:
        return [text]

    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        added_len = len(sentence) + (1 if current_chunk else 0)
        if current_chunk and current_len + added_len > max_len:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_len = len(sentence)
        else:
            current_chunk.append(sentence)
            current_len += added_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def _strip_empty_markdown_headings(lines):
    """
    Remove any Markdown heading line (`#`..`######`) that has no non-empty content
    before the next heading of equal or higher rank (or end of document).
    """
    cleaned = list(lines)
    changed = True

    while changed:
        changed = False
        new_lines = []
        n = len(cleaned)

        for idx, line in enumerate(cleaned):
            header_match = re.match(r"^(#{1,6})\s+.+$", line)
            if not header_match:
                new_lines.append(line)
                continue

            level = len(header_match.group(1))
            has_body = False

            for lookahead in range(idx + 1, n):
                next_line = cleaned[lookahead].strip()
                if not next_line:
                    continue
                next_header = re.match(r"^(#{1,6})\s+.+$", next_line)
                if next_header:
                    if len(next_header.group(1)) <= level:
                        break
                    has_body = True
                    break
                has_body = True
                break

            if has_body:
                new_lines.append(line)
            else:
                changed = True

        compacted = []
        for item in new_lines:
            if item == "" and (not compacted or compacted[-1] == ""):
                continue
            compacted.append(item)
        while compacted and compacted[-1] == "":
            compacted.pop()

        cleaned = compacted

    return cleaned


# Helper functions for disecting star information for Essence upgrades and Crimson Star upgrades
_STAR_CHAR_SET = {"✪", "★", "☆"}
_STAR_ONLY_RE = re.compile(r"^[\s✪★☆]+$")
_INLINE_COLOUR_RE = re.compile(r"(?:^|;)\s*color\s*:\s*([^;]+)", re.IGNORECASE)
_INLINE_OPACITY_RE = re.compile(r"(?:^|;)\s*opacity\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_HEX_COLOUR_RE = re.compile(r"^#([0-9a-f]{3}|[0-9a-f]{6})$", re.IGNORECASE)
_RGB_COLOUR_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9]*\.?[0-9]+))?\s*\)$",
    re.IGNORECASE,
)

_NAMED_STAR_COLOURS: dict[str, int | str] = {
    "gold": 1,
    "orange": 1,
    "yellow": 1,
    "magenta": 2,
    "fuchsia": 2,
    "purple": 2,
    "violet": 2,
    "aqua": 3,
    "cyan": 3,
    "teal": 3,
    "red": "master",
    "crimson": "master",
    "gray": 0,
    "grey": 0,
    "darkgray": 0,
    "darkgrey": 0,
    "lightgray": 0,
    "lightgrey": 0,
    "silver": 0,
    "dimgray": 0,
    "dimgrey": 0,
    "black": 0,
    "white": 0,
}

_CLASS_STAR_COLOURS: dict[str, int | str] = {
    "color-gold": 1,
    "color-yellow": 1,
    "star-gold": 1,
    "star-filled": 1,
    "star-active": 1,
    "color-light_purple": 2,
    "color-light-purple": 2,
    "color-dark_purple": 2,
    "color-dark-purple": 2,
    "color-aqua": 3,
    "color-dark_aqua": 3,
    "color-dark-aqua": 3,
    "color-red": "master",
    "color-dark_red": "master",
    "color-dark-red": "master",
    "color-gray": 0,
    "color-grey": 0,
    "color-dark_gray": 0,
    "color-dark-gray": 0,
    "color-dark_grey": 0,
    "color-dark-grey": 0,
    "color-black": 0,
    "color-white": 0,
    "star-empty": 0,
    "star-unfilled": 0,
    "star-inactive": 0,
}

_STAR_BLOCK_BREAK_TAGS = {"br", "div", "p", "li", "tr", "td", "th", "hr"}


def _classify_star_rgb(r: int, g: int, b: int, alpha: float = 1.0) -> int | str | None:
    if alpha < 0.6:
        return 0
    if max(r, g, b) - min(r, g, b) < 40:
        return 0
    if r >= 150 and g >= 90 and b <= 110 and r > b + 60:
        return 1
    if r >= 140 and b >= 140 and g <= 130:
        return 2
    if g >= 140 and b >= 140 and r <= 130:
        return 3
    if r >= 140 and g <= 110 and b <= 110:
        return "master"
    return None


def _classify_star_colour_value(raw_value: str) -> int | str | None:
    val = raw_value.strip().lower().split("!")[0].strip()
    if val in _NAMED_STAR_COLOURS:
        return _NAMED_STAR_COLOURS[val]

    hex_match = _HEX_COLOUR_RE.match(val)
    if hex_match:
        h = hex_match.group(1)
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return _classify_star_rgb(r, g, b)

    rgb_match = _RGB_COLOUR_RE.match(val)
    if rgb_match:
        r, g, b = int(rgb_match.group(1)), int(rgb_match.group(2)), int(rgb_match.group(3))
        alpha = float(rgb_match.group(4)) if rgb_match.group(4) is not None else 1.0
        return _classify_star_rgb(r, g, b, alpha=alpha)

    return None


def _get_node_star_tier(node: NavigableString, cell: Tag) -> int | str | None:
    colour_tier: int | str | None = None
    curr = node.parent
    while isinstance(curr, Tag):
        style_attr = str(curr.get("style") or "")
        if style_attr:
            op_match = _INLINE_OPACITY_RE.search(style_attr)
            if op_match:
                try:
                    if float(op_match.group(1)) < 0.6:
                        return 0
                except ValueError:
                    pass

        if colour_tier is None:
            for cls in (c.lower() for c in (curr.get("class") or [])):
                if cls in _CLASS_STAR_COLOURS:
                    colour_tier = _CLASS_STAR_COLOURS[cls]
                    break
            if colour_tier is None and style_attr:
                col_match = _INLINE_COLOUR_RE.search(style_attr)
                if col_match:
                    colour_tier = _classify_star_colour_value(col_match.group(1))

        if curr is cell:
            break
        curr = curr.parent

    return colour_tier


def _flush_star_run(
    soup: BeautifulSoup,
    run_entries: list[tuple[NavigableString, int | str | None, str]],
) -> None:
    while run_entries and not run_entries[-1][2]:
        run_entries.pop()
    if not run_entries:
        return

    star_entries = [(n, t, g) for n, t, g in run_entries if g]
    total_stars = sum(len(g) for _, _, g in star_entries)
    if total_stars < 2:
        run_entries.clear()
        return

    glyph_tiers: list[int | str | None] = []
    for _, node_tier, glyphs in star_entries:
        for ch in glyphs:
            if ch == "★":
                glyph_tiers.append(1)
            elif ch == "☆":
                glyph_tiers.append(0)
            else:
                glyph_tiers.append(node_tier)

    if any(t == "master" for t in glyph_tiers):
        run_entries.clear()
        return

    if not any(isinstance(t, int) and t > 0 for t in glyph_tiers):
        run_entries.clear()
        return

    # Only treat unstyled trailing stars as unfilled (0) when filled stars carry explicit styling
    resolved = [t if isinstance(t, int) else 0 for t in glyph_tiers]
    if total_stars == 5 or set(resolved) <= {0, 1}:
        star_count = sum(resolved)
    else:
        run_entries.clear()
        return

    if star_count <= 0:
        run_entries.clear()
        return

    first_node = run_entries[0][0]
    first_text = str(first_node)
    lead_ws = first_text[: len(first_text) - len(first_text.lstrip())]
    last_text = str(run_entries[-1][0])
    trail_ws = last_text[len(last_text.rstrip()) :]

    first_node.replace_with(soup.new_string(f"{lead_ws}{star_count}-Star{trail_ws}"))
    for extra_node, _, _ in run_entries[1:]:
        extra_node.replace_with(soup.new_string(""))

    run_entries.clear()


def _annotate_star_cells(soup: BeautifulSoup) -> None:
    """
    Convert CSS-coloured star clusters (✪/★/☆) inside table cells into explicit
    `N-Star` labels before inline `<span>` styling tags are unwrapped.
    """
    for cell in soup.find_all(["td", "th"]):
        if not any(sym in cell.get_text() for sym in _STAR_CHAR_SET):
            continue

        run_entries: list[tuple[NavigableString, int | str | None, str]] = []

        def walk(container: Tag) -> None:
            for child in list(container.children):
                if isinstance(child, Tag):
                    if child.name == "table":
                        _flush_star_run(soup, run_entries)
                        continue
                    if child.name in _STAR_BLOCK_BREAK_TAGS:
                        _flush_star_run(soup, run_entries)
                        walk(child)
                        _flush_star_run(soup, run_entries)
                    else:
                        walk(child)
                elif type(child) is NavigableString:
                    text = str(child)
                    if not text:
                        continue
                    if _STAR_ONLY_RE.fullmatch(text):
                        glyphs = "".join(ch for ch in text if ch in _STAR_CHAR_SET)
                        if glyphs:
                            run_entries.append((child, _get_node_star_tier(child, cell), glyphs))
                        elif run_entries:
                            run_entries.append((child, None, ""))
                    else:
                        _flush_star_run(soup, run_entries)

        walk(cell)
        _flush_star_run(soup, run_entries)


# === INGESTION LEVEL ===
def parse_raw_html(raw_page, min_content_chars=150):
    page_id = raw_page["page_id"]
    page_title = raw_page["title"]
    revid = raw_page["revid"]
    raw_html = raw_page["raw_html"]

    if should_ignore_title(page_title):
        return None

    encoded_title = quote(page_title.replace(" ", "_"), safe=":/()'")
    page_url = f"https://hypixelskyblock.minecraft.wiki/wiki/{encoded_title}"

    try:
        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")

        initial_text_lower = " ".join(soup.get_text(" ").split()).lower()
        if "candidate for deletion" in initial_text_lower or "ui is missing" in initial_text_lower:
            return None

        banner_selectors = [
            ".messagebox", ".darkmsgbox", ".msgbox", ".ambox",
            ".notice", ".warning", ".stub", "#stub", "[class*='stub']", "[class*='wip']"
        ]
        wip_page_phrases = (
            "work in progress",
            "article is incomplete",
            "article is a stub",
            "candidate for deletion",
        )
        for banner in soup.select(", ".join(banner_selectors)):
            banner_text_lower = " ".join(banner.get_text(" ").split()).lower()
            if any(phrase in banner_text_lower for phrase in wip_page_phrases):
                return None

        unwanted_selectors = [
            ".mw-editsection", ".toc", "style", "script",
            ".reference", ".reflist", ".catlinks", ".vertical-navbox",
            "#catlinks", ".printfooter", ".mw-authority-control",
            ".navbox", ".navbox-container", ".navbox-inner", ".navbox-subgroup",
            "table.navbox", "div.navbox", ".navbox-styles",
            "sup", ".inline-template", ".noprint",
            ".hatnote", ".mcui", ".mcui-Chest", ".tabbernav",
            ".countdownbox", ".widgetbox", "cite",
            ".messagebox-image", ".desktop-hide",
            ".transclude-links", ".hidden", "[style*='display:none']", "[style*='display: none']",
            "form", ".calculator", ".jcConfig", ".jcOutput",
            "[id$='CalcForm']", "[id$='CalcResult']",
            ".mw-collapsible-toggle", ".table-vedbuttons", ".nomobile",
            ".sbte-clock", "[class*='sbte-clock']", ".partialLoaded"
        ]
        for element in soup.select(", ".join(unwanted_selectors)):
            element.decompose()

        maintenance_keywords = [
            "outdated", "reworked", "under construction", "needs to be updated",
            "stub", "admin-only content", "work in progress", "candidate for deletion"
        ]
        box_selectors = [".messagebox", ".darkmsgbox", ".msgbox", ".ambox", ".notice", ".warning"]

        for box in soup.select(", ".join(box_selectors)):
            if not box.parent:
                continue
            box_text = box.get_text().lower()
            if any(keyword in box_text for keyword in maintenance_keywords):
                box.decompose()
                continue

            text_container = box.select_one(".messagebox-text, .msgbox-content")
            if text_container is None:
                if box.name == "table":
                    cells = box.find_all(["td", "th"])
                    text_container = cells[-1] if cells else box
                else:
                    text_container = box

            for br in text_container.find_all("br"):
                br.replace_with("\n")

            first_bold = text_container.find(["b", "strong"])
            if first_bold:
                next_sib = first_bold.next_sibling
                is_standalone_title = (
                    next_sib is None
                    or (isinstance(next_sib, str) and next_sib.startswith("\n"))
                )
                if is_standalone_title:
                    b_text = " ".join(first_bold.get_text().split())
                    if b_text:
                        first_bold.replace_with(soup.new_string(f"**{b_text}**\n"))

            for block_tag in text_container.find_all(["p", "div", "li", "tr"]):
                block_tag.insert_before("\n")
                block_tag.insert_after("\n")

            box_lines = []
            for raw_line in text_container.get_text().splitlines():
                clean_line = " ".join(re.sub(r'[\uE000-\uF8FF]', '', raw_line).split())
                clean_line = re.sub(r'\s+([,\.\?!])', r'\1', clean_line)
                if clean_line:
                    box_lines.append(f"> {clean_line}")

            if box_lines:
                box.replace_with(soup.new_string("\n" + "\n".join(box_lines) + "\n"))
            else:
                box.decompose()

        dynamic_price_selectors = [
            "span[data-auction-house]",
            "span[data-bazaar]",
            ".auction-house-data-output",
            ".bazaar-data-output",
            ".spriteicon",
            ".mw-file-element",
            ".sbte-clock",
            "[class*='sbte-clock']"
        ]
        for dynamic_el in soup.select(", ".join(dynamic_price_selectors)):
            dynamic_el.decompose()

        for math_el in soup.select(".mwe-math-element, math, .mwe-math-fallback-image-inline"):
            tex_annotation = math_el.select_one("annotation[encoding*='tex']")
            raw_tex = tex_annotation.get_text() if tex_annotation else math_el.get("alt", "")

            if raw_tex:
                tex = raw_tex
                tex = re.sub(r"\\text\{([^}]+)\}", r"\1", tex)
                tex = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", tex)

                while r"\frac" in tex:
                    tex = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"({\1} / {\2})", tex)

                tex = re.sub(r"\\sum_\{([^}]+)\}", r"∑_{\1}", tex)
                tex = re.sub(r"\\sum_([a-zA-Z0-9]+)", r"∑_{\1}", tex)

                if r"\begin{cases}" in tex:
                    tex = tex.replace(r"\begin{cases}", "").replace(r"\end{cases}", "")
                    cases = tex.split(r"\\")
                    formatted_cases = []
                    for case in cases:
                        if r"\text" in case or "if" in case or "&" in case:
                            parts = case.split("&")
                            if len(parts) >= 2:
                                val = parts[0].strip()
                                cond = parts[1].replace(r"\text{", "").replace("}", "").strip()
                                formatted_cases.append(f"• {val} : {cond}")
                            else:
                                formatted_cases.append(f"• {case.strip()}")
                        else:
                            formatted_cases.append(case.strip())
                    tex = "\n  " + "\n  ".join(formatted_cases)

                tex = tex.replace(r"\times", " × ").replace(r"\min", "min").replace(r"\max", "max")
                tex = tex.replace(r"\quad", " ").replace(r"\,", " ").replace(r"\;", " ")
                clean_math = " ".join(tex.split())

                math_el.replace_with(soup.new_string(f" {clean_math} "))

        for mtext in soup.find_all("mtext"):
            plain_text = mtext.get_text(strip=True)
            mtext.replace_with(soup.new_string(f" {plain_text} "))

        for mover in reversed(soup.find_all(["mover", "msup"])):
            children = [c for c in mover.children if getattr(c, "name", None) is not None or str(c).strip()]
            if len(children) >= 2:
                base = " ".join(children[0].get_text().split())
                exp = " ".join(children[1].get_text().split())
                mover.replace_with(soup.new_string(f"{base}^{{{exp}}}"))

        for munder in reversed(soup.find_all(["munder", "msub"])):
            mo_el = munder.find("mo", recursive=False)

            if mo_el and any(sym in mo_el.get_text() for sym in ("∑", "Σ", "\u2211", "\u03A3")):
                mo_el.extract()
                raw_sub = " ".join(munder.get_text().split())
                clean_sub = unicodedata.normalize('NFKD', raw_sub)
                munder.replace_with(soup.new_string(f" ∑_{{{clean_sub}}} "))
            elif mo_el:
                base = mo_el.get_text(strip=True)
                mo_el.extract()
                raw_sub = " ".join(munder.get_text().split())
                clean_sub = unicodedata.normalize('NFKD', raw_sub)
                munder.replace_with(soup.new_string(f" {base}_{{{clean_sub}}} "))
            else:
                children = [c for c in munder.children if getattr(c, "name", None) is not None or str(c).strip()]
                if len(children) >= 2:
                    base = children[0].get_text(strip=True)
                    sub = " ".join(children[1].get_text().split())
                    munder.replace_with(soup.new_string(f" {base}_{{{sub}}} "))

        for frac in reversed(soup.find_all("mfrac")):
            children = [child for child in frac.children if getattr(child, "name", None) is not None or str(child).strip()]
            if len(children) >= 2:
                num = " ".join(children[0].get_text().split())
                den = " ".join(children[1].get_text().split())
                frac.replace_with(soup.new_string(f"({{{num}}} / {{{den}}})"))

        for mtr in soup.find_all("mtr"):
            mtd_texts = [" ".join(mtd.get_text().split()) for mtd in mtr.find_all("mtd") if mtd.get_text().strip()]
            if mtd_texts:
                mtr.replace_with(soup.new_string("\n  • " + " : ".join(mtd_texts)))

        unwanted_sections = {
            "history", "trivia", "navigation", "references",
            "gallery", "external links", "dialogue", "profit tables",
            "interface", "items", "calculator", "search"
        }

        for heading in soup.find_all(["h2", "h3", "h4"]):
            if not heading.parent or heading.attrs is None:
                continue

            heading_id = (heading.get("id") or "").lower()
            heading_text = heading.get_text(strip=True).lower()
            curr_level = int(heading.name[1])

            if any(sec in heading_id or sec in heading_text for sec in unwanted_sections):
                target_node = (
                    heading.parent
                    if heading.parent and "mw-heading" in (heading.parent.get("class") or [])
                    else heading
                )
                curr = target_node.next_sibling

                while curr:
                    next_node = curr.next_sibling
                    curr_name = getattr(curr, "name", None)
                    if curr_name in ("h2", "h3", "h4") and int(curr_name[1]) <= curr_level:
                        break
                    if curr_name == "div" and "mw-heading" in (curr.get("class") or []):
                        inner_h = curr.find(["h2", "h3", "h4"])
                        if inner_h and int(inner_h.name[1]) <= curr_level:
                            break
                    if hasattr(curr, "decompose"):
                        curr.decompose()
                    curr = next_node

                target_node.decompose()

        # Extract 1-hop internal wiki links after noise/unwanted sections are removed
        # and before Infoboxes / <a> tags are flattened into plain text
        extracted_links = _extract_wiki_links(soup, page_title)

        infoboxes = soup.select(".portable-infobox, table.infobox, .infobox, .info-wrapper, .item-box, [class*='infobox']")
        for box in infoboxes:
            kv_pairs = []

            for node in box.descendants:
                if getattr(node, "name", None) is None:
                    continue

                if "infobox-header" in node.get("class", []):
                    header_text = node.get_text(" ", strip=True)
                    if header_text and not any(ph in header_text.lower() for ph in ["auction house", "bazaar"]):
                        if kv_pairs and kv_pairs[-1].startswith("\n#### "):
                            kv_pairs.pop()
                        kv_pairs.append(f"\n#### {header_text}")

                elif "infobox-row-container" in node.get("class", []):
                    label_el = node.select_one(".infobox-row-label")
                    val_el = node.select_one(".infobox-row-value")

                    if val_el:
                        has_list_markup = bool(val_el.find(["ul", "ol", "li", "br"]))

                        for li in reversed(val_el.find_all("li")):
                            depth = max(0, len(li.find_parents(["ul", "ol"])) - 1)
                            indent = "  " * depth
                            li_lines = [line.strip() for line in li.get_text().splitlines() if line.strip()]
                            if li_lines:
                                own_text = " ".join(li_lines[0].split())
                                child_block = ("\n" + "\n".join(li_lines[1:])) if len(li_lines) > 1 else ""
                                li.replace_with(soup.new_string(f"\n{indent}• {own_text}{child_block}\n"))
                            else:
                                li.decompose()

                        for br in val_el.find_all("br"):
                            br.replace_with("\n")

                        raw_val_lines = [
                            " ".join(line.split())
                            for line in val_el.get_text().splitlines()
                            if line.strip()
                        ]
                        raw_val_lines = [line for line in raw_val_lines if line != "•"]

                        if label_el:
                            key = label_el.get_text(" ", strip=True)
                            if not key or not raw_val_lines:
                                continue
                            joined_check = " ".join(raw_val_lines)
                            if joined_check == "???" or joined_check.startswith("(not including:"):
                                continue

                            if len(raw_val_lines) > 1 or (has_list_markup and len(raw_val_lines) == 1 and raw_val_lines[0].startswith("• ")):
                                bullet_lines = [
                                    line if line.lstrip().startswith("• ") else f"• {line}"
                                    for line in raw_val_lines
                                ]
                                kv_pairs.append(f"**{key}:**\n" + "\n".join(bullet_lines))
                            else:
                                kv_pairs.append(f"**{key}:** {raw_val_lines[0]}")
                        else:
                            joined_check = " ".join(raw_val_lines)
                            if joined_check and joined_check != "???" and not joined_check.endswith(":"):
                                if len(raw_val_lines) > 1:
                                    bullet_lines = [
                                        line if line.lstrip().startswith("• ") else f"• {line}"
                                        for line in raw_val_lines
                                    ]
                                    kv_pairs.append("\n".join(bullet_lines))
                                else:
                                    kv_pairs.append(raw_val_lines[0])

            if kv_pairs:
                infobox_md = "\n### Infobox Summary\n" + "\n".join(kv_pairs) + "\n"
                box.replace_with(soup.new_string(infobox_md))
            else:
                box.decompose()

        for dialogue_box in soup.select(".textsection-boxed, .mcdialogue"):
            if not dialogue_box.parent:
                continue

            dialogue_lines = []
            line_nodes = dialogue_box.select(".mcdialogue-line")

            if line_nodes:
                for line_el in line_nodes:
                    raw_line = re.sub(r'[\uE000-\uF8FF]', '', line_el.get_text())
                    clean_line = " ".join(raw_line.split())
                    clean_line = re.sub(r'\s+([,\.\?!])', r'\1', clean_line)
                    if clean_line:
                        dialogue_lines.append(f"> {clean_line}")
            else:
                for raw_line in dialogue_box.get_text(separator="\n").splitlines():
                    clean_line = " ".join(re.sub(r'[\uE000-\uF8FF]', '', raw_line).split())
                    clean_line = re.sub(r'\s+([,\.\?!])', r'\1', clean_line)
                    if clean_line:
                        dialogue_lines.append(f"> {clean_line}")

            if dialogue_lines:
                callout_md = "\n" + "\n".join(dialogue_lines) + "\n"
                dialogue_box.replace_with(soup.new_string(callout_md))
            else:
                dialogue_box.decompose()

        for tab in reversed(soup.select(".tabbertab")):
            tab_title = (tab.get("data-title") or tab.get("title") or "").strip()

            first_heading = tab.find(["h2", "h3", "h4"])
            has_matching_heading = (
                first_heading is not None
                and " ".join(first_heading.get_text().split()).lower() == tab_title.lower()
            )

            insert_tab_header = bool(tab_title) and not has_matching_heading
            if insert_tab_header:
                for inner_h in tab.find_all(["h2", "h3", "h4"]):
                    inner_h.name = "h5"
            else:
                for inner_h in tab.find_all(["h2", "h3"]):
                    inner_h.name = "h4"

            if insert_tab_header:
                header_tag = soup.new_tag("h4")
                header_tag.string = tab_title
                tab.insert_before(header_tag)

            tab.unwrap()

        for tabber in soup.select(".tabber, .tabber-container"):
            tabber.unwrap()

        _annotate_star_cells(soup)

        inline_tags = ["a", "span", "b", "strong", "i", "em", "small", "code", "abbr"]
        for tag in soup.find_all(inline_tags):
            tag.unwrap()

        for p in soup.find_all("p"):
            br_tags = p.find_all("br")
            in_boxed_or_collapsible = p.find_parent(class_=["textsection", "mw-collapsible"]) is not None

            if len(br_tags) >= 3 or (in_boxed_or_collapsible and len(br_tags) >= 2):
                for br in br_tags:
                    br.replace_with("\n")
                items = [" ".join(line.split()) for line in p.get_text().splitlines() if line.strip()]
                if items:
                    bullet_block = "\n".join(f"• {item}" for item in items)
                    p.replace_with(soup.new_string(f"\n{bullet_block}\n"))
            else:
                for br in br_tags:
                    br.replace_with(" ")
                p_text = " ".join(p.get_text().split())
                if p_text:
                    prose_blocks = _split_long_prose(p_text, max_len=550)
                    p.replace_with(soup.new_string("\n" + "\n\n".join(prose_blocks) + "\n"))

        for dt in soup.find_all("dt"):
            if not dt.find_parent("table"):
                dt_text = " ".join(dt.get_text().split())
                if dt_text:
                    prev_h = dt.find_previous(["h2", "h3", "h4", "h5"])
                    prev_level = int(prev_h.name[1]) if prev_h else 3
                    level = "#" * min(prev_level + 1, 6)
                    dt.replace_with(soup.new_string(f"\n\n{level} {page_title} - {dt_text}\n\n"))

        for dd in soup.find_all("dd"):
            if not dd.find_parent("table"):
                dd_text = " ".join(dd.get_text().split())
                if dd_text:
                    dd.replace_with(soup.new_string(f"\n• {dd_text}\n"))

        for li in reversed(soup.find_all("li")):
            if not li.find_parent("table"):
                depth = max(0, len(li.find_parents(["ul", "ol"])) - 1)
                indent = "  " * depth
                lines = [line.strip() for line in li.get_text().splitlines() if line.strip()]
                if lines:
                    own_text = " ".join(lines[0].split())
                    child_block = ("\n" + "\n".join(lines[1:])) if len(lines) > 1 else ""
                    li.replace_with(soup.new_string(f"\n{indent}• {own_text}{child_block}\n"))

        invisible_chars_re = re.compile(r"[\uE000-\uF8FF\u200B-\u200F\u202A-\u202E\uFEFF\s]+")
        for level_num in (5, 4, 3, 2):
            for h in list(soup.find_all(f"h{level_num}")):
                if not h.parent:
                    continue
                target_node = (
                    h.parent
                    if h.parent and "mw-heading" in (h.parent.get("class") or [])
                    else h
                )
                heading_subtree = set(target_node.descendants)
                has_content = False

                for el in target_node.next_elements:
                    if el in heading_subtree:
                        continue
                    if getattr(el, "name", None) in ("h2", "h3", "h4", "h5"):
                        if int(el.name[1]) <= level_num:
                            break
                    elif isinstance(el, str) and invisible_chars_re.sub("", el):
                        parent_h = el.find_parent(["h2", "h3", "h4", "h5"])
                        if parent_h and int(parent_h.name[1]) <= level_num:
                            break
                        has_content = True
                        break

                if not has_content:
                    target_node.decompose()

        for h in soup.find_all(["h2", "h3", "h4", "h5"]):
            if not h.parent or h.attrs is None:
                continue
            h_text = " ".join(h.get_text().split())
            if h_text:
                level = "#" * int(h.name[1])
                h.replace_with(soup.new_string(f"\n\n{level} {page_title} - {h_text}\n\n"))

        orphan_arrow_row_re = re.compile(r"^[\s→←↑↓↔➜➔➤|•·\-–—/\\]*$")
        for table in soup.find_all("table"):
            rows = table.find_all("tr")
            table_matrix = []
            active_spans = {}

            for r_idx, row in enumerate(rows):
                cols = []
                c_idx = 0

                def fill_active_spans():
                    nonlocal c_idx
                    while (r_idx, c_idx) in active_spans:
                        cols.append(active_spans.pop((r_idx, c_idx)))
                        c_idx += 1

                fill_active_spans()

                for cell in row.find_all(["th", "td"], recursive=False):
                    fill_active_spans()

                    for collapsible in cell.select(".mw-collapsible-content"):
                        collapsible.decompose()
                    for nested_list in cell.select("ul ul, ol ol"):
                        if len(nested_list.find_all("li")) > 10:
                            nested_list.decompose()

                    for li in cell.find_all("li"):
                        if not li.text.strip().startswith("•"):
                            li.insert_before("• ")
                        li.append(soup.new_string("\n"))

                    for br in cell.find_all("br"):
                        br.replace_with("\n")

                    for block in cell.find_all(["div", "p"]):
                        block.insert_before(" ")

                    cell_text = cell.get_text()
                    lines = [line.strip() for line in cell_text.splitlines() if line.strip()]
                    clean_cell_text = " <br> ".join(lines).replace("|", "\\|")

                    rowspan = int(cell.get("rowspan", 1) or 1)
                    colspan = int(cell.get("colspan", 1) or 1)

                    for dr in range(rowspan):
                        for dc in range(colspan):
                            if dr == 0:
                                cols.append(clean_cell_text)
                            else:
                                active_spans[(r_idx + dr, c_idx + dc)] = clean_cell_text

                    c_idx += colspan

                fill_active_spans()

                if cols and any(cols) and not all(orphan_arrow_row_re.fullmatch(c) for c in cols):
                    table_matrix.append(cols)

            if table_matrix:
                max_cols = max(len(row) for row in table_matrix)
                normalized_matrix = [row + [""] * (max_cols - len(row)) for row in table_matrix]

                banner_rows = {
                    r_idx
                    for r_idx, row in enumerate(normalized_matrix)
                    if len(set(row)) == 1 and row[0] != ""
                }

                non_banner_indices = [i for i in range(len(normalized_matrix)) if i not in banner_rows]
                check_indices = non_banner_indices if non_banner_indices else list(range(len(normalized_matrix)))
                active_cols = [
                    c_idx
                    for c_idx in range(max_cols)
                    if any(normalized_matrix[r_idx][c_idx] != "" for r_idx in check_indices)
                ]

                if active_cols:
                    cleaned_matrix = []
                    for r_idx, row in enumerate(normalized_matrix):
                        filtered_row = [row[c_idx] for c_idx in active_cols]
                        if r_idx in banner_rows and len(filtered_row) > 1:
                            filtered_row = [filtered_row[0]] + [""] * (len(filtered_row) - 1)
                        cleaned_matrix.append(filtered_row)

                    col_count = len(active_cols)
                    md_table = ["| " + " | ".join(row) + " |" for row in cleaned_matrix]
                    if len(md_table) > 1:
                        separator = "| " + " | ".join(["---"] * col_count) + " |"
                        md_table.insert(1, separator)

                    table_markdown = "\n\n" + "\n".join(md_table) + "\n\n"
                    table.replace_with(soup.new_string(table_markdown))

        clean_text = soup.get_text(separator="\n")
        clean_text = re.sub(r'[\uE000-\uF8FF]', '', clean_text)

        clean_text = re.sub(
            r'[\U0001D400-\U0001D7FF]+',
            lambda m: unicodedata.normalize('NFKC', m.group(0)),
            clean_text
        )

        clean_text = re.sub(r'[\u200B-\u200F\u202A-\u202E\uFEFF]', '', clean_text)
        clean_text = re.sub(r'[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]', ' ', clean_text)

        ignored_exact_lines = {
            "loading calculator...",
            "if the calculator fails to load up, please report to an administrator.",
            "search script not loaded yet.",
            "• tab 1",
        }
        hex_raw_prefix = "{{CommandPageRow|command=/thehex /hecks /hex|"
        hex_table_lines = [
            "| /thehex <br> /hecks <br> /hex |",
            "| --- |",
            "| Opens the Hex menu. Condition: Only with Cookie Buff and Prosperous Museum Rank |",
        ]
        clean_lines = []
        for raw_line in clean_text.splitlines():
            line = raw_line.strip()
            if not line:
                if clean_lines and clean_lines[-1] != "":
                    clean_lines.append("")
                continue
            if line.lower() in ignored_exact_lines:
                continue
            if line.startswith(hex_raw_prefix):
                if clean_lines and clean_lines[-1] != "":
                    clean_lines.append("")
                clean_lines.extend(hex_table_lines)
                clean_lines.append("")
                continue
            is_structural = line.startswith(("#", "**", "•", "|", ">"))
            if not is_structural and len(line) < 10:
                continue
            if not is_structural and len(line) > 550:
                for sub_block in _split_long_prose(line, max_len=550):
                    clean_lines.append(sub_block)
                    clean_lines.append("")
                continue
            clean_lines.append(line)

        while clean_lines and clean_lines[-1] == "":
            clean_lines.pop()

        clean_lines = _strip_empty_markdown_headings(clean_lines)

        formatted_content = "\n".join(clean_lines)
        formatted_content = re.sub(r'\s+([,\.\?!])', r'\1', formatted_content)
        formatted_content = re.sub(r'[ \t]{2,}', ' ', formatted_content)

        lower_formatted = formatted_content.lower()
        if "ui is missing" in lower_formatted or "candidate for deletion" in lower_formatted:
            return None

        non_header_lines = [
            ln for ln in formatted_content.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        substantive_chars = sum(len(ln) for ln in non_header_lines)
        if not non_header_lines or substantive_chars < min_content_chars:
            return None

        api_query = urlencode({
            "action": "parse",
            "page": page_title,
            "prop": "text|revid|pageid",
            "redirects": 1,
            "format": "json",
        })

        return {
            "page_id": page_id,
            "title": page_title,
            "revid": revid,
            "content": formatted_content,
            "links": extracted_links,
            "url": page_url,
            "api_url": f"{API_URL}?{api_query}",
        }

    except Exception as exc:
        err_msg = (
            f"PARSE_FAILED for '{page_title}' "
            f"(ID: {page_id} | RevID: {revid} | URL: {page_url}): {type(exc).__name__}: {exc}"
        )
        logging.getLogger("wiki_smoke_tests").exception(err_msg)
        print(f"\n[!] {err_msg}\n")
        raise RuntimeError(err_msg) from exc


# === SMOKE TESTS & LOGGING ===
def setup_error_logger(log_path=LOG_PATH):
    logger = logging.getLogger("wiki_smoke_tests")
    logger.setLevel(logging.WARNING)
    if not logger.handlers:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_smoke_tests(page_data, logger, max_line_chars=1200, max_table_row_chars=5000):
    title = page_data["title"]
    page_id = page_data["page_id"]
    content = page_data["content"]
    warnings = []

    lines = content.splitlines()
    prev_table_cols = None
    empty_headers_stack = []
    in_infobox = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()

        if stripped == "### Infobox Summary":
            in_infobox = True
        elif stripped.startswith("## "):
            in_infobox = False

        header_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if header_match:
            level = len(header_match.group(1))
            if not in_infobox:
                if empty_headers_stack and level > empty_headers_stack[-1][1]:
                    empty_headers_stack.clear()
                else:
                    while empty_headers_stack and empty_headers_stack[-1][1] >= level:
                        h_line, _, h_text = empty_headers_stack.pop()
                        warnings.append(f"EMPTY_HEADER (line {h_line}): '{h_text}'")
                empty_headers_stack.append((idx, level, stripped))
        elif stripped:
            empty_headers_stack.clear()

        is_structural = (
            stripped.startswith("#")
            or stripped.startswith("**")
            or stripped.startswith("•")
            or stripped.startswith("|")
            or stripped.startswith(">")
        )
        if not is_structural and 0 < len(stripped) < 10:
            warnings.append(f"SHORT_PROSE_LINE (line {idx}, len={len(stripped)}): '{stripped}'")

        is_table_row = stripped.startswith("|") and stripped.endswith("|")
        line_limit = max_table_row_chars if is_table_row else max_line_chars
        if len(stripped) > line_limit:
            warnings.append(f"EXCESSIVE_LINE_LENGTH (line {idx}, len={len(stripped)} > {line_limit})")

        if is_table_row:
            unescaped_row = re.sub(r"\\\|", "", stripped)
            col_count = unescaped_row.count("|") - 1
            if prev_table_cols is not None and col_count != prev_table_cols:
                warnings.append(f"BROKEN_MD_TABLE (line {idx}, expected {prev_table_cols} cols, got {col_count})")
            prev_table_cols = col_count
        else:
            prev_table_cols = None

    for h_line, _, h_text in empty_headers_stack:
        warnings.append(f"EMPTY_HEADER (line {h_line}): '{h_text}'")

    html_tags = (
        r"div|span|p|a|img|table|tr|td|th|thead|tbody|ul|ol|li|dl|dt|dd|"
        r"h[1-6]|b|strong|i|em|u|s|small|sub|sup|code|pre|blockquote|hr|style|script|font|center"
    )
    leaked_html = re.findall(rf"</?(?:{html_tags})(?:\s[^>]*)?/?>", content, flags=re.IGNORECASE)
    if leaked_html:
        warnings.append(f"LEAKED_HTML ({len(leaked_html)} matches): {leaked_html[:3]}")

    leaked_latex = re.findall(r"\\(?:frac|sum|text|mathbf|begin|end|times|left|right)\b", content)
    if leaked_latex:
        warnings.append(f"LEAKED_LATEX ({len(leaked_latex)} matches): {leaked_latex[:3]}")

    leaked_math_unicode = re.findall(r"[\U0001D400-\U0001D7FF]+", content)
    if leaked_math_unicode:
        warnings.append(f"LEAKED_MATH_UNICODE ({len(leaked_math_unicode)} matches): {leaked_math_unicode[:3]}")

    for warning in warnings:
        logger.warning(f"[{title} | ID:{page_id}] {warning}")

    return warnings


# === API LEVEL & CACHE SYNCHRONISATION ===
IGNORED_TITLE_SUFFIXES = ("/collection_ui", "_collection_ui", "/collection ui", "/ui", "/alpha", "/year")


def _api_get_with_backoff(session, params, max_retries=4, base_backoff=2.0):
    response = None
    for attempt in range(max_retries + 1):
        response = session.get(API_URL, params=params)
        if response.status_code == 200:
            return response

        if response.status_code in (429, 503) and attempt < max_retries:
            retry_after = response.headers.get("Retry-After")
            wait_time = (
                float(retry_after)
                if retry_after and retry_after.isdigit()
                else base_backoff * (2 ** attempt)
            )
            print(f"[!] HTTP {response.status_code} rate-limited. Backing off for {wait_time:.1f}s...")
            time.sleep(wait_time)
            continue

        return response
    return response


def should_ignore_title(title):
    lower_title = title.strip().lower()
    if lower_title == "changelog" or lower_title.startswith("changelog/"):
        return True
    if lower_title.endswith(IGNORED_TITLE_SUFFIXES):
        return True
    if re.search(r"(?:^|[/\s_-])year\s*\d+", lower_title) or "/year" in lower_title:
        return True
    if re.search(r"\badmin\b", lower_title):
        return True
    return False


def get_single_page(title, db_path=DB_PATH, force_refresh=False):
    if should_ignore_title(title):
        print(f"[~] Skipped '{title}' (ignored Admin/UI/Alpha/Year page)")
        return None
    raw_page = fetch_raw_page(title, db_path=db_path, force_refresh=force_refresh)
    if not raw_page:
        return None
    parsed = parse_raw_html(raw_page)
    if parsed:
        save_page_links(parsed["page_id"], parsed["title"], parsed["links"], db_path=db_path)
    else:
        # Page became a stub/WIP/deletion candidate; remove any stale copy
        delete_stale_pages([raw_page["page_id"]], db_path=db_path)
    return parsed


def fetch_allpages_metadata(limit=None, session=None, delay=0.4):
    """
    Fetch canonical non-redirect pages along with their live `pageid` and `lastrevid`
    in batches of 500 so local SQLite revisions can be diffed without re-downloading HTML.
    """
    if session is None:
        session = requests.Session(impersonate="chrome120")
        session.headers.update(HEADERS)

    pages_meta = {}
    gapcontinue = None
    fetch_all = limit is None

    while fetch_all or len(pages_meta) < limit:
        batch_size = 500 if fetch_all else min(500, limit - len(pages_meta))
        params = {
            "action": "query",
            "generator": "allpages",
            "gapnamespace": 0,
            "gapfilterredir": "nonredirects",
            "gaplimit": batch_size,
            "prop": "info",
            "format": "json",
        }
        if gapcontinue:
            params["gapcontinue"] = gapcontinue

        response = _api_get_with_backoff(session, params)
        if response.status_code != 200:
            print(f"[!] generator=allpages HTTP Error {response.status_code}")
            break

        data = response.json()
        pages_dict = data.get("query", {}).get("pages", {})
        for info in pages_dict.values():
            pid = info.get("pageid")
            title = info.get("title", "")
            revid = info.get("lastrevid")
            if pid is None or not title or revid is None:
                continue
            if should_ignore_title(title):
                continue
            pages_meta[int(pid)] = {
                "page_id": int(pid),
                "title": title,
                "revid": int(revid),
            }

        gapcontinue = data.get("continue", {}).get("gapcontinue")
        if not gapcontinue:
            break

        if delay > 0:
            time.sleep(delay)

    return pages_meta


def fetch_allpages_titles(limit=100, session=None, seed=None, delay=0.5):
    meta = fetch_allpages_metadata(limit=None if seed is not None else limit, session=session, delay=delay)
    titles = [info["title"] for info in sorted(meta.values(), key=lambda x: x["page_id"])]

    if seed is not None:
        rng = random.Random(seed)
        if limit is not None and limit < len(titles):
            return rng.sample(titles, limit)
        rng.shuffle(titles)

    return titles


_LINK_STRIP_SELECTORS = ", ".join([
    ".mw-editsection", ".toc", "style", "script",
    ".reference", ".reflist", ".catlinks", ".vertical-navbox",
    "#catlinks", ".printfooter", ".mw-authority-control",
    ".navbox", ".navbox-container", ".navbox-inner", ".navbox-subgroup",
    "table.navbox", "div.navbox", ".navbox-styles",
    "sup", ".inline-template", ".noprint",
    ".hatnote", ".mcui", ".mcui-Chest", ".tabbernav",
    ".countdownbox", ".widgetbox", "cite", ".nomobile",
    ".sbte-clock", "[class*='sbte-clock']",
])

_UNWANTED_LINK_SECTIONS = {
    "history", "trivia", "navigation", "references",
    "gallery", "external links", "dialogue", "profit tables",
    "interface", "items", "calculator", "search",
}


def extract_links_fast(raw_page):
    """Lightweight DOM pass that extracts 1-hop wiki links without full Markdown rendering."""
    page_title = raw_page["title"]
    if should_ignore_title(page_title):
        return []

    try:
        soup = BeautifulSoup(raw_page["raw_html"], "lxml")
    except Exception:
        soup = BeautifulSoup(raw_page["raw_html"], "html.parser")

    for el in soup.select(_LINK_STRIP_SELECTORS):
        el.decompose()

    for heading in soup.find_all(["h2", "h3", "h4"]):
        if not heading.parent or heading.attrs is None:
            continue
        heading_id = (heading.get("id") or "").lower()
        heading_text = heading.get_text(strip=True).lower()
        curr_level = int(heading.name[1])

        if any(sec in heading_id or sec in heading_text for sec in _UNWANTED_LINK_SECTIONS):
            target_node = (
                heading.parent
                if heading.parent and "mw-heading" in (heading.parent.get("class") or [])
                else heading
            )
            curr = target_node.next_sibling
            while curr:
                next_node = curr.next_sibling
                curr_name = getattr(curr, "name", None)
                if curr_name in ("h2", "h3", "h4") and int(curr_name[1]) <= curr_level:
                    break
                if curr_name == "div" and "mw-heading" in (curr.get("class") or []):
                    inner_h = curr.find(["h2", "h3", "h4"])
                    if inner_h and int(inner_h.name[1]) <= curr_level:
                        break
                if hasattr(curr, "decompose"):
                    curr.decompose()
                curr = next_node
            target_node.decompose()

    return _extract_wiki_links(soup, page_title)


def rebuild_link_graph(db_path=DB_PATH, force=False):
    """Populate `page_links` offline from `raw_html` rows stored in SQLite."""
    init_db(db_path)
    total_edges = 0
    total_pages = 0

    with _connect_db(db_path) as conn:
        conn.row_factory = sqlite3.Row
        already_linked = set()
        if not force:
            already_linked = {
                r[0] for r in conn.execute("SELECT DISTINCT from_page_id FROM page_links").fetchall()
            }

        total_rows = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        print(f"[*] Scanning {total_rows} cached pages ({len(already_linked)} already have links)...", flush=True)

        cursor = conn.execute("SELECT page_id, title, raw_html FROM pages ORDER BY page_id")
        for idx, row in enumerate(cursor, start=1):
            pid = row["page_id"]
            if not force and pid in already_linked:
                continue

            links = extract_links_fast(dict(row))
            save_page_links(pid, row["title"], links, db_path=db_path, conn=conn)
            total_edges += len(links)
            total_pages += 1

            if idx % 250 == 0:
                conn.commit()
                print(
                    f"[*] Progress: {idx}/{total_rows} scanned | {total_pages} newly linked ({total_edges} edges)",
                    flush=True,
                )

        conn.commit()

    print(f"[*] Rebuilt 1-hop link graph: {total_edges} new edges across {total_pages} pages.", flush=True)
    return {"pages": total_pages, "edges": total_edges}


def sync_wiki_cache(db_path=DB_PATH, delay=0.15):
    """
    Reconcile the local SQLite cache against live MediaWiki `pageid` + `lastrevid` metadata:
    1. Prune cached `page_id`s that were deleted, converted into redirects, or now ignored.
    2. Re-fetch and re-parse ONLY pages whose `revid` increased (e.g. post-update edits)
       or newly created canonical pages.
    3. Refresh `page_links` for every updated/added page.
    Returns deleted and dirty `page_id`s so ChromaDB/FTS5 can purge and re-index them.
    """
    logger = setup_error_logger()
    init_db(db_path)
    session = requests.Session(impersonate="chrome120")
    session.headers.update(HEADERS)

    print("[*] Fetching live MediaWiki page & revision index...")
    live_meta = fetch_allpages_metadata(limit=None, session=session, delay=min(delay, 0.4))
    if not live_meta:
        raise RuntimeError("Aborting sync: MediaWiki returned 0 live pages (possible network or rate-limit failure).")

    with _connect_db(db_path) as conn:
        cached_rows = conn.execute("SELECT page_id, title, revid FROM pages").fetchall()
        cached_meta = {
            int(pid): {"page_id": int(pid), "title": title, "revid": int(revid)}
            for pid, title, revid in cached_rows
        }

        stale_ids = sorted(set(cached_meta.keys()) - set(live_meta.keys()))
        deleted_count = delete_stale_pages(stale_ids, db_path=db_path, conn=conn)
        conn.commit()

    if deleted_count:
        print(f"[~] Pruned {deleted_count} obsolete/redirected/deleted page(s) from {db_path}.")

    to_fetch = []
    unchanged_count = 0
    for pid, live_info in sorted(live_meta.items()):
        cached_info = cached_meta.get(pid)
        if cached_info is None or cached_info["revid"] != live_info["revid"] or cached_info["title"] != live_info["title"]:
            to_fetch.append((pid, live_info["title"], cached_info is None))
        else:
            unchanged_count += 1

    print(
        f"[*] Sync diff: {unchanged_count} unchanged | {len(to_fetch)} new/updated | {deleted_count} deleted"
    )

    updated_ids = []
    added_ids = []
    extra_deleted_ids = list(stale_ids)

    with _connect_db(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for idx, (pid, title, is_new) in enumerate(to_fetch, start=1):
            raw_page, _ = fetch_raw_page(
                title,
                db_path=db_path,
                force_refresh=True,
                session=session,
                return_cache_flag=True,
                conn=conn,
            )
            if not raw_page:
                logger.warning(f"[{title} | ID:{pid}] SYNC_FETCH_FAILED")
                if delay > 0:
                    time.sleep(delay)
                continue

            parsed = parse_raw_html(raw_page)
            if not parsed:
                delete_stale_pages([raw_page["page_id"]], db_path=db_path, conn=conn)
                extra_deleted_ids.append(raw_page["page_id"])
                print(f"[~] ({idx}/{len(to_fetch)}) Pruned '{title}' (became empty/WIP/deletion candidate)")
            else:
                save_page_links(parsed["page_id"], parsed["title"], parsed["links"], db_path=db_path, conn=conn)
                warnings = run_smoke_tests(parsed, logger)
                status = f"WARN ({len(warnings)})" if warnings else "PASS"
                tag = "NEW" if is_new else "UPD"
                print(
                    f"[{tag}] ({idx}/{len(to_fetch)}) {parsed['title']} "
                    f"| revid={parsed['revid']} | links={len(parsed['links'])} | Smoke: {status}"
                )
                if is_new:
                    added_ids.append(parsed["page_id"])
                else:
                    updated_ids.append(parsed["page_id"])

            if idx % 25 == 0:
                conn.commit()
            if delay > 0:
                time.sleep(delay)

        conn.commit()

    return {
        "unchanged_count": unchanged_count,
        "updated_page_ids": updated_ids,
        "added_page_ids": added_ids,
        "deleted_page_ids": sorted(set(extra_deleted_ids)),
    }


def get_batch_pages(
    limit=100,
    db_path=DB_PATH,
    force_refresh=False,
    delay=0.75,
    seed=None,
    offline_only=False,
):
    logger = setup_error_logger()
    init_db(db_path)

    if offline_only:
        titles = get_all_db_titles(db_path=db_path, limit=limit, seed=seed)
        print(f"[*] Loaded {len(titles)} titles directly from {db_path} (offline mode).\n")
        session = None
    else:
        session = requests.Session(impersonate="chrome120")
        session.headers.update(HEADERS)
        titles = fetch_allpages_titles(limit=limit, session=session, seed=seed, delay=delay)
        print(f"[*] Retrieved {len(titles)} titles via allpages.\n")

    results = []
    with _connect_db(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for idx, title in enumerate(titles, start=1):
            if should_ignore_title(title):
                print(f"[~] ({idx}/{len(titles)}) Skipped '{title}' (ignored Admin/UI/Alpha/Year page)")
                continue

            if offline_only:
                raw_page = get_cached_page(title, db_path=db_path, conn=conn)
                from_cache = True
            else:
                raw_page, from_cache = fetch_raw_page(
                    title,
                    db_path=db_path,
                    force_refresh=force_refresh,
                    session=session,
                    return_cache_flag=True,
                    conn=conn,
                )

            if not raw_page:
                logger.warning(f"[{title}] FETCH_FAILED")
                if not from_cache and delay > 0:
                    time.sleep(delay)
                continue

            page_data = parse_raw_html(raw_page)
            if not page_data:
                if not from_cache:
                    delete_stale_pages([raw_page["page_id"]], db_path=db_path, conn=conn)
                    conn.commit()
                print(f"[~] ({idx}/{len(titles)}) Skipped '{title}' (ignored / empty / WIP / deletion page)")
            else:
                save_page_links(page_data["page_id"], page_data["title"], page_data["links"], db_path=db_path, conn=conn)
                conn.commit()
                warnings = run_smoke_tests(page_data, logger)
                status = f"WARN ({len(warnings)} issues logged)" if warnings else "PASS"
                print(
                    f"[+] ({idx}/{len(titles)}) {page_data['title']} "
                    f"| Chars: {len(page_data['content'])} | Links: {len(page_data['links'])} | Smoke Test: {status}"
                )
                results.append(page_data)

            if not from_cache and delay > 0:
                time.sleep(delay)

    return results


if __name__ == "__main__":
    if "--rebuild-links" in sys.argv:
        force_flag = "--force" in sys.argv
        stats = rebuild_link_graph(force=force_flag)
        print(f"[*] Done: {stats['edges']} edges across {stats['pages']} cached pages.")
    else:
        sync_summary = sync_wiki_cache(delay=0.15)
        print("\n" + "=" * 80)
        print(
            f"SYNC COMPLETE: {sync_summary['unchanged_count']} unchanged | "
            f"{len(sync_summary['updated_page_ids'])} updated | "
            f"{len(sync_summary['added_page_ids'])} added | "
            f"{len(sync_summary['deleted_page_ids'])} deleted. "
            f"Check '{LOG_PATH}' for any warnings."
        )
        print("=" * 80)