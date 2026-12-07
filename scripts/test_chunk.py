import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypixel_sb_rag.config import DB_PATH

# 2. Check what is currently saved in the KV table_store
print('\n=== SQLITE table_store ENTRIES ===')
with sqlite3.connect(DB_PATH) as conn:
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