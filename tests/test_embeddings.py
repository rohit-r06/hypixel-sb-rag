import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from hypixel_sb_rag.index.embeddings import get_chroma_collection


class EmbeddingIndexTests(unittest.TestCase):
    def test_collection_reset_removes_stale_vectors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collection = get_chroma_collection(
                chroma_path=temp_dir,
                collection_name="test_collection",
            )
            collection.upsert(
                ids=["stale"],
                embeddings=[[0.1, 0.2]],
                documents=["stale chunk"],
            )

            rebuilt_collection = get_chroma_collection(
                chroma_path=temp_dir,
                collection_name="test_collection",
                reset=True,
            )
            self.assertEqual(rebuilt_collection.count(), 0)


if __name__ == "__main__":
    unittest.main()
