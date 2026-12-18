import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from hypixel_sb_rag.ingest import chunker, scraper


class ChunkerTests(unittest.TestCase):
    def test_chunk_pages_reuses_splitters_across_pages(self):
        pages = [
            {
                "page_id": page_id,
                "title": f"Test Page {page_id}",
                "revid": 1,
                "url": "",
                "content": f"# Test Page {page_id}\n\nSubstantive article text for page {page_id}.",
            }
            for page_id in (1, 2)
        ]
        create_splitters = chunker._create_splitters

        with patch.object(chunker, "_create_splitters", wraps=create_splitters) as factory:
            docs = chunker.chunk_pages(pages)

        self.assertEqual(factory.call_count, 1)
        self.assertEqual({doc.metadata["page_id"] for doc in docs}, {1, 2})

    def test_get_batch_chunks_streams_pages_through_process_worker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "cache.db")
            log_path = str(Path(temp_dir) / "chunk.log")
            scraper.init_db(db_path)
            scraper.save_raw_page(
                page_id=1,
                title="Test Page",
                revid=1,
                raw_html=(
                    "<p>This page has enough substantive article text to be "
                    "parsed into a useful chunk for testing the parallel worker. "
                    "The content continues with additional details about the item, "
                    "its properties, and how players can use it in the game.</p>"
                ),
                db_path=db_path,
            )

            with (
                patch.object(chunker, "CHUNK_LOG_PATH", log_path),
                patch.object(chunker.os, "cpu_count", return_value=2),
            ):
                docs = chunker.get_batch_chunks(db_path=db_path, persist_tables=False)

        self.assertTrue(docs)
        self.assertEqual(docs[0].metadata["title"], "Test Page")


if __name__ == "__main__":
    unittest.main()
