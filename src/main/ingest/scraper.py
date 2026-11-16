""" 
Author: RR
Python Version: 3.10.12
Purpose: 
- Ingest skyblock data through MediaWiki API
- Cache raw HTML in SQLite before parsing
- Format and clean data so that it is ready to be chunked
"""
import re
import sqlite3
import unicodedata
from curl_cffi import requests
from bs4 import BeautifulSoup

API_URL = "https://hypixelskyblock.minecraft.wiki/api.php"
DB_PATH = "hypixel_cache.db"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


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


def get_cached_page(title, db_path=DB_PATH):
    init_db(db_path)
    normalised_title = title.replace("_", " ")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT page_id, title, revid, raw_html, cached_at
            FROM pages
            WHERE title = ? OR title = ?
            """,
            (title, normalised_title),
        ).fetchone()
    return dict(row) if row else None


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


def fetch_raw_page(title, db_path=DB_PATH, force_refresh=False):
    if not force_refresh:
        cached = get_cached_page(title, db_path=db_path)
        if cached:
            print(f"[*] Loaded '{cached['title']}' (revid: {cached['revid']}) from {db_path}")
            return cached

    session = requests.Session(impersonate="chrome120")
    session.headers.update(HEADERS)

    # API Request Parameters
    params = {
        "action": "parse",
        "page": title,
        "prop": "text|revid|pageid",
        "format": "json"
    }
    
    response = session.get(API_URL, params=params)

    # Debug
    if response.status_code != 200:
        print(f"[!] Parse HTTP Error {response.status_code} at URL: {response.url}")
        print(f"[!] Response content:\n{response.text[:500]}")
        return None

    # JSONify the data
    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        print(f"[!] Failed to decode JSON for page '{title}'.")
        print(f"[!] Server response preview:\n{response.text[:500]}")
        return None
    
    if "error" in data:
        print(f"[!] API Error: {data['error'].get('info')}")
        return None

    parse_info = data["parse"]
    page_id = parse_info["pageid"]
    page_title = parse_info["title"]
    revid = parse_info["revid"]
    raw_html = parse_info["text"]["*"]

    save_raw_page(page_id, page_title, revid, raw_html, db_path=db_path)
    print(f"[*] Cached '{page_title}' (revid: {revid}) to {db_path}")

    return {
        "page_id": page_id,
        "title": page_title,
        "revid": revid,
        "raw_html": raw_html,
    }


def parse_raw_html(raw_page):
    page_id = raw_page["page_id"]
    page_title = raw_page["title"]
    revid = raw_page["revid"]
    raw_html = raw_page["raw_html"]

    # Soup is a data parser/cleaner
    soup = BeautifulSoup(raw_html, "html.parser")

    # Get rid of footer, UI element noise, editor tags, and citations
    unwanted_selectors = [
        ".mw-editsection", ".toc", "style", "script", 
        ".reference", ".reflist", ".catlinks", ".vertical-navbox",
        "#catlinks", ".printfooter", ".mw-authority-control",
        ".navbox", ".navbox-container", ".navbox-inner", ".navbox-subgroup",
        "table.navbox", "div.navbox", ".navbox-styles",
        "sup", "abbr", ".inline-template", ".noprint",
        ".hatnote", ".mcui", ".mcui-Chest", ".tabber", ".tabber-container"
    ]
    for element in soup.select(", ".join(unwanted_selectors)):
        element.decompose()

    # Approximation to remove sections where we have outdated data
    maintenance_keywords = ["outdated", "reworked", "under construction", "needs to be updated", "stub"]
    box_selectors = [".darkmsgbox", ".msgbox", ".ambox", ".notice", ".warning"]
    
    for box in soup.select(", ".join(box_selectors)):
        box_text = box.get_text().lower()
        if any(keyword in box_text for keyword in maintenance_keywords):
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
                if header_text and not any(ph in header_text.lower() for ph in ["auction house prices", "bazaar"]):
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
                    if val and val != "???":
                        kv_pairs.append(val)

        if kv_pairs:
            infobox_md = "\n### Infobox Summary\n" + "\n".join(kv_pairs) + "\n"
            box.replace_with(soup.new_string(infobox_md))
        else:
            box.decompose()

    # Unwrap inline formatting elements to unify text streams within paragraphs
    inline_tags = ["a", "span", "b", "strong", "i", "em", "small", "code"]
    for tag in soup.find_all(inline_tags):
        tag.unwrap()

    # Replace <p> tags with inline merged text blocks
    for p in soup.find_all("p"):
        p_text = " ".join(p.get_text().split())
        if p_text:
            p.replace_with(soup.new_string(f"\n{p_text}\n"))

    # Process <dd> definition list items into clean single-line blocks
    for dd in soup.find_all("dd"):
        dd_text = " ".join(dd.get_text().split())
        if dd_text:
            dd.replace_with(soup.new_string(f"\n{dd_text}\n"))

    # Process <li> elements outside tables into clean single-line bullet points
    for li in soup.find_all("li"):
        if not li.find_parent("table"):
            li_text = " ".join(li.get_text().split())
            if li_text:
                li.replace_with(soup.new_string(f"\n• {li_text}\n"))

    # Format remaining page headings cleanly into Markdown headers with the item title context
    for h in soup.find_all(["h2", "h3", "h4"]):
        h_text = " ".join(h.get_text().split())
        if h_text:
            level = "##" if h.name == "h2" else ("###" if h.name == "h3" else "####")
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
            md_table = ["| " + " | ".join(row) + " |" for row in normalized_matrix]

            if md_table:
                if len(md_table) > 1:
                    separator = "| " + " | ".join(["---"] * max_cols) + " |"
                    md_table.insert(1, separator)
                
                table_markdown = "\n" + "\n".join(md_table) + "\n"
                table.replace_with(soup.new_string(table_markdown))

    # Output structured text with soup (soup!)    
    clean_text = soup.get_text(separator="\n", strip=True)
    clean_text = re.sub(r'[\uE000-\uF8FF]', '', clean_text)

    # Clean up mathematical alphanumeric symbols
    clean_text = re.sub(
        r'[\U0001D400-\U0001D7FF]+',
        lambda m: unicodedata.normalize('NFKC', m.group(0)),
        clean_text
    )

    clean_lines = [line for line in clean_text.splitlines() if line.strip()]
    formatted_content = "\n".join(clean_lines)
    formatted_content = re.sub(r'\s+([,\.\?!])', r'\1', formatted_content)

    # Final pass: normalise Unicode spaces, strip zero-width chars, and collapse duplicate spaces
    formatted_content = re.sub(r'[\u200B-\u200D\uFEFF]', '', formatted_content)
    formatted_content = re.sub(r'[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]', ' ', formatted_content)
    formatted_content = re.sub(r'[ \t]{2,}', ' ', formatted_content)
    
    return {
        "page_id": page_id,
        "title": page_title,
        "revid": revid,
        "content": formatted_content,
        "url": f"https://hypixelskyblock.minecraft.wiki/wiki/{page_title.replace(' ', '_')}"
    }


def get_single_page(title, db_path=DB_PATH, force_refresh=False):
    raw_page = fetch_raw_page(title, db_path=db_path, force_refresh=force_refresh)
    if not raw_page:
        return None
    return parse_raw_html(raw_page)


if __name__ == "__main__":
    page_data = get_single_page("Bazaar")
    if page_data:
        print(f"[+] Title: {page_data['title']}")
        print(f"[+] Page ID: {page_data['page_id']}")
        print(f"[+] Revision ID: {page_data['revid']}")
        print(f"[+] Total Characters: {len(page_data['content'])}\n")
        print("--- Extracted Clean Content ---")
        print(page_data["content"])