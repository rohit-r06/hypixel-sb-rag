import sqlite3
import sys
from scraper import get_cached_page, parse_raw_html

# 2. Check what is currently saved in the KV table_store
print('\n=== SQLITE table_store ENTRIES ===')
with sqlite3.connect('hypixel_cache.db') as conn:
    rows = conn.execute(
        '''
        SELECT table_id, section, length(table_markdown), table_markdown
        FROM table_store
        WHERE title = ?
        ''',
        (sys.argv[1],),
    ).fetchall()
    for tid, sec, length, md in rows:
        print(f'\n--- {tid} | {sec} ({length} chars) ---')
        print(md)