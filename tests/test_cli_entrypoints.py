import subprocess
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CliEntrypointTests(unittest.TestCase):
    def test_rag_server_health_and_ask_endpoints(self):
        from src.hypixel_sb_rag.query import rag

        embed_model = object()
        calls = {}

        def fake_answer_query(**kwargs):
            calls.update(kwargs)
            return {
                "query": "how do i get a tier xii flower minion",
                "answer": "Test answer",
                "sources": [],
                "latency_ms": 1,
            }

        original_loader = rag.load_embedding_model
        original_answer_query = rag.answer_query
        rag.load_embedding_model = lambda model_name: embed_model
        rag.answer_query = fake_answer_query
        try:
            app = rag.create_app(llm_model="test-model", top_k=7)
            with TestClient(app) as client:
                health = client.get("/health")
                response = client.post(
                    "/ask",
                    json={"prompt": "/ask how do i get a tier xii flower minion"},
                )
        finally:
            rag.load_embedding_model = original_loader
            rag.answer_query = original_answer_query

        self.assertEqual(health.json(), {"status": "ok", "llm_model": "test-model"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Test answer")
        self.assertIs(calls["embed_model"], embed_model)
        self.assertEqual(calls["top_k"], 7)

    def test_rag_cli_runs_as_src_module(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.hypixel_sb_rag.query.rag",
                "--help",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Query the Hypixel SkyBlock RAG pipeline", result.stdout)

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
