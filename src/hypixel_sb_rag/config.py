from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"

DB_PATH = str(DATA_DIR / "hypixel_cache.db")
CHROMA_PATH = str(DATA_DIR / "chroma_db")
ERROR_LOG_PATH = str(LOG_DIR / "potential_errors.log")
CHUNK_ERROR_LOG_PATH = str(LOG_DIR / "potential_chunk_errors.log")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "qwen2.5:3b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_TOP_K = 4
