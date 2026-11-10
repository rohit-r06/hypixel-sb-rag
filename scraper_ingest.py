""" 
Author: RR
Python Version: 3.10.12
Purpose: 
- Ingest skyblock data through MediaWiki API
- Cache local revisions of wiki data in local SQLite database
- Extract and chunk text into ChromaDB via CUDA-acclerated embeddings
"""

import os
import time
import sqlite3
from curl_cffi import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

API_URL = "https://hypixelskyblock.minecraft.wiki/api.php"
HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
DB_PATH = "hypixel_cache.db"
CHROMA_PATH = "./chroma_db"

# SQLite
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS page_cache
                 (page_id INTEGER PRIMARY KEY, revid INTEGER, title TEXT)''')
    conn.commit()
    return conn

# Test for making a single page
def get_single_page(title):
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
    revid = parse_info["revid"]
    raw_html = parse_info["text"]["*"]
    
    # Soup is a data parser/cleaner
    soup = BeautifulSoup(raw_html, "html.parser")

    # Get rid of footer and UI element noise
    unwanted_selectors = [
        ".mw-editsection", ".toc", "style", "script", 
        ".reference", ".reflist", ".catlinks", ".vertical-navbox",
        "#catlinks", ".printfooter", ".mw-authority-control",
        ".navbox", ".navbox-container", ".navbox-inner", ".navbox-subgroup",
        "table.navbox", "div.navbox", ".navbox-styles"
    ]
    for element in soup.select(", ".join(unwanted_selectors)):
        element.decompose()

    # Strip out History, Trivia and Navigation sections (more noise reduction)
    unwanted_sections = {"history", "trivia", "navigation", "references", "gallery", "external links"}
    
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



    # Format HTML Tables into .md tables for structured RAG context
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        md_table = []

        for row in rows:
            cols = []

            for cell in row.find_all(["th", "td"]):
                # Inplace formatting to achieve proper markdown tables

                # List items
                for li in cell.find_all("li"):
                    if not li.text.strip().startswith("•"):
                        li.insert_before("• ")
                    li.append(soup.new_string("\n"))

                # Line break
                for br in cell.find_all("br"):
                    br.replace_with("\n")
                
                cell_text = cell.get_text()

                # Remove blank lines
                lines = [line.strip() for line in cell_text.splitlines() if line.strip()]
                clean_cell_text = " <br> ".join(lines).replace("|", "\\|")
                cols.append(clean_cell_text)
                
            if cols and any(cols):  # Only append non-empty rows
                md_table.append("| " + " | ".join(cols) + " |")
        
        if md_table:
            # Add a Markdown header separator line after the first row
            if len(md_table) > 1:
                header_col_count = md_table[0].count("|") - 1
                separator = "| " + " | ".join(["---"] * header_col_count) + " |"
                md_table.insert(1, separator)
            
            table_markdown = "\n" + "\n".join(md_table) + "\n"
            table.replace_with(soup.new_string(table_markdown))

    # Output structured text with soup (soup!)    
    clean_text = soup.get_text(separator="\n", strip=True)

    clean_lines = [line for line in clean_text.splitlines() if line.strip()]
    formatted_content = "\n".join(clean_lines)
    
    return {
        "page_id": page_id,
        "title": parse_info["title"],
        "revid": revid,
        "content": formatted_content,
        "url": f"https://hypixelskyblock.minecraft.wiki/wiki/{title.replace(' ', '_')}"
    }


page_data = get_single_page("Hyperion")
if page_data:
    print(f"[+] Title: {page_data['title']}")
    print(f"[+] Page ID: {page_data['page_id']}")
    print(f"[+] Revision ID: {page_data['revid']}")
    print(f"[+] Total Characters: {len(page_data['content'])}\n")
    print("--- Extracted Clean Content ---")
    print(page_data["content"])