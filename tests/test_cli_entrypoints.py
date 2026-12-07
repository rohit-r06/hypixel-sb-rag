import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CliEntrypointTests(unittest.TestCase):
    def test_embeddings_cli_runs_directly_from_its_file(self):
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "src/hypixel_sb_rag/index/embeddings.py"),
                "--help",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Build ChromaDB vector index", result.stdout)
