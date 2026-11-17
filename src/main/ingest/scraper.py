""" 
Author: RR
Python Version: 3.10.12
Purpose: 
- Ingest skyblock data through MediaWiki API
- Cache raw HTML in SQLite before parsing
- Format and clean data so that it is ready to be chunked
"""
import logging
import random
import re
import sqlite3
import time
import unicodedata
from curl_cffi import requests
from bs4 import BeautifulSoup
from urllib.parse import quote, urlencode

API_URL = "https://hypixelskyblock.minecraft.wiki/api.php"
DB_PATH = "hypixel_cache.db"
LOG_PATH = "potential_errors.log"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# === DATABASE LEVEL ===
def init_db(db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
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


def get_cached_page(title, db_path=DB_PATH, conn=None):
    normalised_title = title.replace("_", " ")
    owns_conn = conn is None
    if owns_conn:
        init_db(db_path)
        conn = sqlite3.connect(db_path)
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
    with sqlite3.connect(db_path) as conn:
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


def save_raw_page(page_id, title, revid, raw_html, db_path=DB_PATH):
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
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

    # API Request Parameters
    params = {
        "action": "parse",
        "page": title,
        "prop": "text|revid|pageid",
        "format": "json"
    }

    response = _api_get_with_backoff(session, params)

    # Debug
    if response.status_code != 200:
        print(f"[!] Parse HTTP Error {response.status_code} at URL: {response.url}")
        print(f"[!] Response content:\n{response.text[:500]}")
        return (None, False) if return_cache_flag else None

    # JSONify the data
    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        print(f"[!] Failed to decode JSON for page '{title}'.")
        print(f"[!] Server response preview:\n{response.text[:500]}")
        return (None, False) if return_cache_flag else None

    if "error" in data:
        print(f"[!] API Error: {data['error'].get('info')}")
        return (None, False) if return_cache_flag else None

    parse_info = data["parse"]
    page_id = parse_info["pageid"]
    page_title = parse_info["title"]
    revid = parse_info["revid"]
    raw_html = parse_info["text"]["*"]

    save_raw_page(page_id, page_title, revid, raw_html, db_path=db_path)
    print(f"[*] Cached '{page_title}' (revid: {revid}) to {db_path}")

    page_dict = {
        "page_id": page_id,
        "title": page_title,
        "revid": revid,
        "raw_html": raw_html,
    }
    return (page_dict, False) if return_cache_flag else page_dict


# === INGESTION LEVEL ===
def parse_raw_html(raw_page, min_content_chars=150):
    page_id = raw_page["page_id"]
    page_title = raw_page["title"]
    revid = raw_page["revid"]
    raw_html = raw_page["raw_html"]

    # Soup is a data parser/cleaner
    soup = BeautifulSoup(raw_html, "html.parser")

    # Get rid of UI noise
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
        ".mw-collapsible-toggle", ".table-vedbuttons", ".nomobile"
    ]
    for element in soup.select(", ".join(unwanted_selectors)):
        element.decompose()

    # Remove outdated/admin banners and format informational message boxes cleanly
    maintenance_keywords = [
        "outdated", "reworked", "under construction", "needs to be updated", "stub", "admin-only content"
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

        # Promote a leading bold title only when followed by a newline/block boundary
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

        # Insert explicit newlines only around real block boundaries, then extract without separator="\n"
        # so adjacent unwrapped inline spans/italics stay on the same line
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

    # Strip dynamic API elements completely (images, real-time market data, etc.)
    dynamic_price_selectors = [
        "span[data-auction-house]", 
        "span[data-bazaar]", 
        ".auction-house-data-output", 
        ".bazaar-data-output",
        ".spriteicon",
        ".mw-file-element"
    ]
    for dynamic_el in soup.select(", ".join(dynamic_price_selectors)):
        dynamic_el.decompose()

    # Parse MediaWiki Math containers first to utilize LaTeX annotations when available
    for math_el in soup.select(".mwe-math-element, math, .mwe-math-fallback-image-inline"):
        tex_annotation = math_el.select_one("annotation[encoding*='tex']")
        raw_tex = tex_annotation.get_text() if tex_annotation else math_el.get("alt", "")
        
        if raw_tex:
            tex = raw_tex
            
            # 1. Standardize text blocks \text{...} -> ...
            tex = re.sub(r"\\text\{([^}]+)\}", r"\1", tex)
            tex = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", tex)
            
            # 2. Convert fractions \frac{num}{den} -> ({num} / {den})
            while r"\frac" in tex:
                tex = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"({\1} / {\2})", tex)
            
            # 3. Format summations \sum_{sub} -> ∑_{sub}
            tex = re.sub(r"\\sum_\{([^}]+)\}", r"∑_{\1}", tex)
            tex = re.sub(r"\\sum_([a-zA-Z0-9]+)", r"∑_{\1}", tex)
            
            # 4. Format piecewise functions \begin{cases} ... \end{cases}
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
            
            # 5. Clean up operators and symbols
            tex = tex.replace(r"\times", " × ").replace(r"\min", "min").replace(r"\max", "max")
            tex = tex.replace(r"\quad", " ").replace(r"\,", " ").replace(r"\;", " ")
            clean_math = " ".join(tex.split())
            
            math_el.replace_with(soup.new_string(f" {clean_math} "))

    # Fallback MathML processing for unannotated MathML tags (inner elements first)
    # Reformat mathematical text
    for mtext in soup.find_all("mtext"):
        plain_text = mtext.get_text(strip=True)
        mtext.replace_with(soup.new_string(f" {plain_text} "))

    # Superscript parsing
    for mover in reversed(soup.find_all(["mover", "msup"])):
        children = [c for c in mover.children if getattr(c, "name", None) is not None or str(c).strip()]
        if len(children) >= 2:
            base = " ".join(children[0].get_text().split())
            exp = " ".join(children[1].get_text().split())
            mover.replace_with(soup.new_string(f"{base}^{{{exp}}}"))

    # Subscript/Underscript parsing
    for munder in reversed(soup.find_all(["munder", "msub"])):
        mo_el = munder.find("mo", recursive=False)
        
        if mo_el and any(sym in mo_el.get_text() for sym in ("∑", "Σ", "\u2211", "\u03A3")):
            mo_el.extract()  # Extract the sigma operator node to leave only the subscript payload
            
            # Extract text and convert Mathematical Unicode characters (e.g. 𝐓𝐨𝐤𝐞𝐧 -> Token)
            raw_sub = " ".join(munder.get_text().split())
            clean_sub = unicodedata.normalize('NFKD', raw_sub)
            
            # Format directly as ∑_{subscript}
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

    # Fraction parsing (run after inner subscripts/superscripts are formatted)
    for frac in reversed(soup.find_all("mfrac")):
        children = [child for child in frac.children if getattr(child, "name", None) is not None or str(child).strip()]
        if len(children) >= 2:
            num = " ".join(children[0].get_text().split())
            den = " ".join(children[1].get_text().split())
            frac.replace_with(soup.new_string(f"({{{num}}} / {{{den}}})"))

    # Process MathML tables/cases (piecewise functions) into structured lines
    for mtr in soup.find_all("mtr"):
        mtd_texts = [" ".join(mtd.get_text().split()) for mtd in mtr.find_all("mtd") if mtd.get_text().strip()]
        if mtd_texts:
            mtr.replace_with(soup.new_string("\n  • " + " : ".join(mtd_texts)))

    # Strip out History, Trivia and Navigation sections (more noise reduction)
    unwanted_sections = {
        "history", "trivia", "navigation", "references", 
        "gallery", "external links", "dialogue", "profit tables", "interface", "items"
    }
    
    for heading in soup.find_all(["h2", "h3"]):
        heading_id = heading.get("id", "").lower()
        heading_text = heading.get_text(strip=True).lower()
        
        if any(sec in heading_id or sec in heading_text for sec in unwanted_sections):
            target_node = heading.parent if heading.parent and "mw-heading" in heading.parent.get("class", []) else heading
            curr = target_node.next_sibling

            while curr:
                next_node = curr.next_sibling
                if curr.name in ["h2", "h3"] or (getattr(curr, "name", None) == "div" and "mw-heading" in curr.get("class", [])):
                    break
                if hasattr(curr, "decompose"):
                    curr.decompose()
                curr = next_node
                
            target_node.decompose()

    # Process Infoboxes into explicit key-value strings before general section processing
    infoboxes = soup.select(".portable-infobox, table.infobox, .infobox, .info-wrapper, .item-box, [class*='infobox']")
    for box in infoboxes:
        kv_pairs = []

        for node in box.descendants:
            if getattr(node, "name", None) is None:
                continue
            
            # Sub-headers within infoboxes
            if "infobox-header" in node.get("class", []):
                header_text = node.get_text(" ", strip=True)
                # Ignore empty header placeholders left over from dynamic price removal
                if header_text and not any(ph in header_text.lower() for ph in ["auction house", "bazaar"]):
                    if kv_pairs and kv_pairs[-1].startswith("\n#### "):
                        kv_pairs.pop()
                    kv_pairs.append(f"\n#### {header_text}")

            # Extract row labels and values cleanly on a single line
            elif "infobox-row-container" in node.get("class", []):
                label_el = node.select_one(".infobox-row-label")
                val_el = node.select_one(".infobox-row-value")

                if label_el and val_el:
                    key = label_el.get_text(" ", strip=True)
                    val = val_el.get_text(" ", strip=True)
                    # Filter out key-value pairs with empty or useless dynamic placeholder values
                    if key and val and val != "???" and not val.startswith("(not including:"):
                        kv_pairs.append(f"**{key}:** {val}")
                elif val_el and not label_el:
                    val = val_el.get_text(" ", strip=True)
                    if val and val != "???" and not val.endswith(":"):
                        kv_pairs.append(val)

        if kv_pairs:
            infobox_md = "\n### Infobox Summary\n" + "\n".join(kv_pairs) + "\n"
            box.replace_with(soup.new_string(infobox_md))
        else:
            box.decompose()

    # Convert Minecraft dialogue and boxed callout sections into Markdown blockquotes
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

    # Flatten tabber containers while preserving each tab's data-title as a subheading
    for tab in reversed(soup.select(".tabbertab")):
        tab_title = (tab.get("data-title") or tab.get("title") or "").strip()

        # Check if the tab panel already contains a leading heading matching tab_title
        first_heading = tab.find(["h2", "h3", "h4"])
        has_matching_heading = (
            first_heading is not None
            and " ".join(first_heading.get_text().split()).lower() == tab_title.lower()
        )

        # Demote inner headings inside tabs so they stay nested beneath the tab header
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

    # Unwrap inline formatting elements to unify text streams within paragraphs
    inline_tags = ["a", "span", "b", "strong", "i", "em", "small", "code", "abbr"]
    for tag in soup.find_all(inline_tags):
        tag.unwrap()

    # Replace <p> tags with inline merged text blocks (or bullet lists when <br> is used as a list separator)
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
                p.replace_with(soup.new_string(f"\n{p_text}\n"))

    # Process <dt> definition terms outside tables as subheadings nested under the active section
    for dt in soup.find_all("dt"):
        if not dt.find_parent("table"):
            dt_text = " ".join(dt.get_text().split())
            if dt_text:
                prev_h = dt.find_previous(["h2", "h3", "h4", "h5"])
                prev_level = int(prev_h.name[1]) if prev_h else 3
                level = "#" * min(prev_level + 1, 6)
                dt.replace_with(soup.new_string(f"\n\n{level} {page_title} - {dt_text}\n\n"))

    # Process <dd> definition list items outside tables as bullet points so short item names (e.g. "Dirt Rod") are preserved
    for dd in soup.find_all("dd"):
        if not dd.find_parent("table"):
            dd_text = " ".join(dd.get_text().split())
            if dd_text:
                dd.replace_with(soup.new_string(f"\n• {dd_text}\n"))

    # Process <li> elements bottom-up so nested lists (e.g. Forging/Crafting trees) keep their hierarchy
    for li in reversed(soup.find_all("li")):
        if not li.find_parent("table"):
            depth = max(0, len(li.find_parents(["ul", "ol"])) - 1)
            indent = "  " * depth
            lines = [line.strip() for line in li.get_text().splitlines() if line.strip()]
            if lines:
                own_text = " ".join(lines[0].split())
                child_block = ("\n" + "\n".join(lines[1:])) if len(lines) > 1 else ""
                li.replace_with(soup.new_string(f"\n{indent}• {own_text}{child_block}\n"))

    # Drop empty headings left behind after stripping stub/maintenance banners or empty tab panels
    for level_num in (5, 4, 3, 2):
        for h in list(soup.find_all(f"h{level_num}")):
            if not h.parent:
                continue
            target_node = (
                h.parent
                if h.parent and "mw-heading" in h.parent.get("class", [])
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
                elif isinstance(el, str) and el.strip():
                    parent_h = el.find_parent(["h2", "h3", "h4", "h5"])
                    if parent_h and int(parent_h.name[1]) <= level_num:
                        break
                    has_content = True
                    break

            if not has_content:
                target_node.decompose()

    # Format remaining page headings cleanly into Markdown headers with the item title context
    for h in soup.find_all(["h2", "h3", "h4", "h5"]):
        h_text = " ".join(h.get_text().split())
        if h_text:
            level = "#" * int(h.name[1])
            # Prepend the page title to preserve vector search context across split chunks
            h.replace_with(soup.new_string(f"\n\n{level} {page_title} - {h_text}\n\n"))

    # Format HTML Tables into .md tables for structured RAG context
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        table_matrix = []
        active_spans = {}  # Tracks (row_idx, col_idx) -> cell_text for active rowspan/colspan cells

        # Extract raw cells and expand rowspan/colspan across rows and columns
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

                # Strip collapsible/recursive raw-material trees inside recipe cells while keeping direct ingredients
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

            if cols and any(cols):
                table_matrix.append(cols)

        if table_matrix:
            max_cols = max(len(row) for row in table_matrix)
            normalized_matrix = [row + [""] * (max_cols - len(row)) for row in table_matrix]

            # Identify rows that are uniform full-width colspan banners
            banner_rows = {
                r_idx
                for r_idx, row in enumerate(normalized_matrix)
                if len(set(row)) == 1 and row[0] != ""
            }

            # Drop columns that are empty across all non-banner rows (e.g. padded XP tables)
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

    # Output structured text with soup (soup!)    
    clean_text = soup.get_text(separator="\n")
    clean_text = re.sub(r'[\uE000-\uF8FF]', '', clean_text)

    # Clean up mathematical alphanumeric symbols
    clean_text = re.sub(
        r'[\U0001D400-\U0001D7FF]+',
        lambda m: unicodedata.normalize('NFKC', m.group(0)),
        clean_text
    )

    # Strip zero-width & directional marks (e.g. &lrm; / \u200e) and normalise Unicode spaces
    clean_text = re.sub(r'[\u200B-\u200F\u202A-\u202E\uFEFF]', '', clean_text)
    clean_text = re.sub(r'[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]', ' ', clean_text)

    # Filter out stray short non-structural fragments while preserving blank lines between tables
    ignored_exact_lines = {
        "loading calculator...",
        "if the calculator fails to load up, please report to an administrator.",
    }
    clean_lines = []
    for raw_line in clean_text.splitlines():
        line = raw_line.strip()
        if not line:
            if clean_lines and clean_lines[-1] != "":
                clean_lines.append("")
            continue
        if line.lower() in ignored_exact_lines:
            continue
        is_structural = line.startswith(("#", "**", "•", "|", ">"))
        if not is_structural and len(line) < 10:
            continue
        clean_lines.append(line)

    while clean_lines and clean_lines[-1] == "":
        clean_lines.pop()

    formatted_content = "\n".join(clean_lines)
    formatted_content = re.sub(r'\s+([,\.\?!])', r'\1', formatted_content)
    formatted_content = re.sub(r'[ \t]{2,}', ' ', formatted_content)

    encoded_title = quote(page_title.replace(" ", "_"), safe=":/()'")
    api_query = urlencode({
        "action": "parse",
        "page": page_title,
        "prop": "text|revid|pageid",
        "format": "json",
    })

    if len(formatted_content) < min_content_chars:
        return None
    
    return {
        "page_id": page_id,
        "title": page_title,
        "revid": revid,
        "content": formatted_content,
        "url": f"https://hypixelskyblock.minecraft.wiki/wiki/{encoded_title}",
        "api_url": f"{API_URL}?{api_query}",
    }

# If abnormalities with formatting occur, catch them here and address them
def setup_error_logger(log_path=LOG_PATH):
    logger = logging.getLogger("wiki_smoke_tests")
    logger.setLevel(logging.WARNING)
    if not logger.handlers:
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

        # Track whether we are currently inside the Infobox Summary block
        if stripped == "### Infobox Summary":
            in_infobox = True
        elif stripped.startswith("## "):
            in_infobox = False

        # 2. Detect Markdown headers with 0 characters / no content beneath them (ignoring Infobox subheaders)
        header_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if header_match:
            level = len(header_match.group(1))
            if not in_infobox:
                if empty_headers_stack and level > empty_headers_stack[-1][1]:
                    # A deeper child subheading satisfies parent container headings above it
                    empty_headers_stack.clear()
                else:
                    while empty_headers_stack and empty_headers_stack[-1][1] >= level:
                        h_line, _, h_text = empty_headers_stack.pop()
                        warnings.append(f"EMPTY_HEADER (line {h_line}): '{h_text}'")
                empty_headers_stack.append((idx, level, stripped))
        elif stripped:
            empty_headers_stack.clear()

        # 3. Short line check applied strictly to raw prose lines (ignores headers, KV pairs, bullets, tables, callouts)
        is_structural = (
            stripped.startswith("#")
            or stripped.startswith("**")
            or stripped.startswith("•")
            or stripped.startswith("|")
            or stripped.startswith(">")
        )
        if not is_structural and 0 < len(stripped) < 10:
            warnings.append(f"SHORT_PROSE_LINE (line {idx}, len={len(stripped)}): '{stripped}'")

        # 4. Excessive single-line length (catches unsplit widgets/lists before chunking)
        is_table_row = stripped.startswith("|") and stripped.endswith("|")
        line_limit = max_table_row_chars if is_table_row else max_line_chars
        if len(stripped) > line_limit:
            warnings.append(f"EXCESSIVE_LINE_LENGTH (line {idx}, len={len(stripped)} > {line_limit})")

        # 5. Broken Markdown table column consistency
        if stripped.startswith("|") and stripped.endswith("|"):
            col_count = stripped.count("|") - 1
            if prev_table_cols is not None and col_count != prev_table_cols:
                warnings.append(f"BROKEN_MD_TABLE (line {idx}, expected {prev_table_cols} cols, got {col_count})")
            prev_table_cols = col_count
        else:
            prev_table_cols = None

    # Catch any empty headers left at the very end of the document
    for h_line, _, h_text in empty_headers_stack:
        warnings.append(f"EMPTY_HEADER (line {h_line}): '{h_text}'")

    # 5. Leaked HTML markup (checks real HTML tag names, ignoring Minecraft placeholders like <visitor>)
    html_tags = (
        r"div|span|p|a|img|table|tr|td|th|thead|tbody|ul|ol|li|dl|dt|dd|"
        r"h[1-6]|b|strong|i|em|u|s|small|sub|sup|code|pre|blockquote|hr|style|script|font|center"
    )
    leaked_html = re.findall(rf"</?(?:{html_tags})(?:\s[^>]*)?/?>", content, flags=re.IGNORECASE)
    if leaked_html:
        warnings.append(f"LEAKED_HTML ({len(leaked_html)} matches): {leaked_html[:3]}")

    # 6. Leaked raw LaTeX commands or unnormalised Mathematical Unicode
    leaked_latex = re.findall(r"\\(?:frac|sum|text|mathbf|begin|end|times|left|right)\b", content)
    if leaked_latex:
        warnings.append(f"LEAKED_LATEX ({len(leaked_latex)} matches): {leaked_latex[:3]}")

    leaked_math_unicode = re.findall(r"[\U0001D400-\U0001D7FF]+", content)
    if leaked_math_unicode:
        warnings.append(f"LEAKED_MATH_UNICODE ({len(leaked_math_unicode)} matches): {leaked_math_unicode[:3]}")

    for warning in warnings:
        logger.warning(f"[{title} | ID:{page_id} {warning}")

    return warnings

# === API LEVEL ===
IGNORED_TITLE_SUFFIXES = ("/collection_ui", "_collection_ui", "/collection ui", "/ui", "/alpha", "/year")

# Helper function to avoid bad requests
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


# Ignore ADMIN, UI, Alpha, and Changelog pages
def should_ignore_title(title):
    lower_title = title.strip().lower()
    if lower_title == "changelog" or lower_title.startswith("changelog/"):
        return True
    if lower_title.endswith(IGNORED_TITLE_SUFFIXES):
        return True
    if re.search(r"\badmin\b", lower_title):
        return True
    return False


def get_single_page(title, db_path=DB_PATH, force_refresh=False):
    if should_ignore_title(title):
        print(f"[~] Skipped '{title}' (ignored Admin/UI/Alpha page)")
        return None
    raw_page = fetch_raw_page(title, db_path=db_path, force_refresh=force_refresh)
    if not raw_page:
        return None
    return parse_raw_html(raw_page)


def fetch_allpages_titles(limit=100, session=None, seed=None, delay=0.5):
    if session is None:
        session = requests.Session(impersonate="chrome120")
        session.headers.update(HEADERS)

    titles = []
    apcontinue = None
    fetch_all = seed is not None or limit is None

    while fetch_all or len(titles) < limit:
        batch_size = 500 if fetch_all else min(500, limit - len(titles))
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": 0,
            "apfilterredir": "nonredirects",
            "aplimit": batch_size,
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue

        response = _api_get_with_backoff(session, params)
        if response.status_code != 200:
            print(f"[!] allpages HTTP Error {response.status_code}")
            break

        data = response.json()
        pages = data.get("query", {}).get("allpages", [])
        titles.extend(
            page["title"]
            for page in pages
            if not should_ignore_title(page["title"])
        )

        apcontinue = data.get("continue", {}).get("apcontinue")
        if not apcontinue:
            break

        if delay > 0:
            time.sleep(delay)

    if seed is not None:
        rng = random.Random(seed)
        if limit is not None and limit < len(titles):
            return rng.sample(titles, limit)
        rng.shuffle(titles)

    return titles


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
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for idx, title in enumerate(titles, start=1):
            if should_ignore_title(title):
                print(f"[~] ({idx}/{len(titles)}) Skipped '{title}' (ignored UI/Alpha page)")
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
                print(f"[~] ({idx}/{len(titles)}) Skipped '{title}' (tiny / empty / template page)")
            else:
                warnings = run_smoke_tests(page_data, logger)
                status = f"WARN ({len(warnings)} issues logged)" if warnings else "PASS"
                print(
                    f"[+] ({idx}/{len(titles)}) {page_data['title']} "
                    f"| Chars: {len(page_data['content'])} | Smoke Test: {status}"
                )
                results.append(page_data)

            # Sleep ONLY after an actual HTTP API call (never for SQLite cache hits)
            if not from_cache and delay > 0:
                time.sleep(delay)

    return results

if __name__ == "__main__":
    batch_results = get_batch_pages(limit=None, delay=0.5, seed=42, offline_only=False)
    print("\n" + "=" * 80)
    print(f"BATCH COMPLETE: {len(batch_results)} valid pages parsed. Check '{LOG_PATH}' for any warnings.")
    print("=" * 80)