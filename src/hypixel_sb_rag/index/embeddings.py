"""
Author: RR
Purpose:
- Generate GPU-accelerated MiniLM embeddings from chunker.py Documents
- Upsert chunks and metadata into a persistent local ChromaDB vector store
- Maintain a SQLite FTS5 index for exact title and SkyBlock jargon matching
- Provide hybrid RRF retrieval that hydrates KV-offloaded tables via SQLite
"""
import argparse
import re
import sqlite3
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chromadb
import numpy as np
import torch
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from hypixel_sb_rag.config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DB_PATH,
    EMBED_MODEL_NAME,
    RETRIEVAL_TOP_K,
)
from hypixel_sb_rag.ingest.chunker import get_batch_chunks, resolve_table_chunks

COLLECTION_NAME = "hypixel_skyblock_wiki"

_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "from", "get",
    "how", "i", "in", "is", "it", "me", "of", "on", "obtain", "or",
    "the", "to", "what", "when", "where", "which", "with", "you", "your",
}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding_model(
    model_name: str = EMBED_MODEL_NAME,
    device: str | None = None,
) -> SentenceTransformer:
    target_device = device or get_device()
    print(f"[*] Loading local embedding model '{model_name}' on device: {target_device}")
    return SentenceTransformer(
        model_name,
        device=target_device,
        local_files_only=True,
    )


def get_chroma_collection(
    chroma_path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    Path(chroma_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _prune_stale_chunks(
    collection: chromadb.Collection,
    valid_chunk_ids: set[str],
    batch_size: int = 2000,
) -> int:
    """
    Remove vectors from ChromaDB whose chunk_id no longer exists in the latest
    corpus (e.g. when a wiki page's revid updates and old chunks are superseded).
    """
    existing = collection.get(include=[])
    existing_ids = set(existing.get("ids", []))
    stale_ids = sorted(existing_ids - valid_chunk_ids)

    if not stale_ids:
        return 0

    for i in range(0, len(stale_ids), batch_size):
        collection.delete(ids=stale_ids[i : i + batch_size])

    return len(stale_ids)


# === SQLITE FTS5 KEYWORD INDEX ===
def _rebuild_fts_index(docs: list[Document], db_path: str = DB_PATH) -> None:
    """
    Rebuild a SQLite FTS5 virtual table over all indexed chunks so exact item names
    and SkyBlock terms can be matched lexically alongside ChromaDB dense search.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks_fts")
        conn.execute("""
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                title,
                section,
                content,
                tokenize='porter unicode61'
            )
        """)
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, title, section, content) VALUES (?, ?, ?, ?)",
            [
                (
                    str(doc.metadata["chunk_id"]),
                    str(doc.metadata.get("title", "")),
                    str(doc.metadata.get("section", "")),
                    doc.page_content,
                )
                for doc in docs
            ],
        )


def _fts_search_ids(query: str, limit: int = 25, db_path: str = DB_PATH) -> list[str]:
    """
    Query SQLite FTS5 with BM25 column weights prioritising exact title matches
    (10.0) over section headers (3.0) and body text (1.0).
    """
    tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    keywords = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    if not keywords:
        return []

    # Deduplicate while preserving order
    unique_keywords = list(dict.fromkeys(keywords))
    fts_query = " OR ".join(f'"{kw}"' for kw in unique_keywords)

    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if not table_exists:
            return []

        rows = conn.execute(
            """
            SELECT chunk_id
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts, 10.0, 3.0, 1.0)
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    return [str(row[0]) for row in rows]


def build_vector_index(
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBED_MODEL_NAME,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    embed_batch_size: int = 128,
    upsert_batch_size: int = 2000,
    limit: int | None = None,
) -> None:
    """
    Run the full ingestion-to-vector pipeline:
    1. Chunk cached wiki pages & persist oversized tables to SQLite `table_store`.
    2. Encode all chunks (prose, inline tables, and table semantic keys) with MiniLM.
    3. Upsert vectors and metadata into ChromaDB, prune stale IDs, and rebuild FTS5.
    """
    start_time = time.perf_counter()

    docs = get_batch_chunks(
        limit=limit,
        db_path=db_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        persist_tables=True,
    )
    if not docs:
        print("[!] No documents returned from chunker. Aborting embedding build.")
        return

    model = load_embedding_model(model_name=model_name)
    collection = get_chroma_collection(
        chroma_path=chroma_path,
        collection_name=collection_name,
    )

    texts = [doc.page_content for doc in docs]
    ids = [str(doc.metadata["chunk_id"]) for doc in docs]
    metadatas = [dict(doc.metadata) for doc in docs]

    print(f"\n[*] Encoding {len(texts)} chunks (batch_size={embed_batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=embed_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Guard against non-finite floats before ChromaDB ingestion
    if not np.isfinite(embeddings).all():
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"[*] Upserting {len(ids)} vectors into ChromaDB ('{chroma_path}/{collection_name}')...")
    for i in range(0, len(ids), upsert_batch_size):
        end = i + upsert_batch_size
        collection.upsert(
            ids=ids[i:end],
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )

    pruned_count = 0
    if limit is None:
        pruned_count = _prune_stale_chunks(collection, valid_chunk_ids=set(ids))

    print(f"[*] Rebuilding SQLite FTS5 keyword index in '{db_path}'...")
    _rebuild_fts_index(docs, db_path=db_path)

    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 80)
    print(
        f"VECTOR + FTS5 INDEX COMPLETE in {elapsed:.1f}s | "
        f"Collection count: {collection.count()} chunks "
        f"(pruned stale: {pruned_count})"
    )
    print("=" * 80)


def _ensure_top_page_obtaining(
    ranked_cids: list[str],
    doc_map: dict[str, Document],
    dense_sim: dict[str, float],
    collection: chromadb.Collection,
    k: int,
    asks_how_to_get: bool,
) -> list[str]:
    """
    When the player asks how to acquire/craft an item and a single wiki page dominates
    rank 1, ensure that page's `Obtaining` chunk is present in the top-k results
    without exceeding k chunks.
    """
    if not asks_how_to_get or not ranked_cids:
        return ranked_cids[:k]

    top_title = str(doc_map[ranked_cids[0]].metadata.get("title", "")).strip()
    if not top_title:
        return ranked_cids[:k]

    has_top_obtaining = any(
        str(doc_map[cid].metadata.get("title", "")).lower() == top_title.lower()
        and "obtaining" in str(doc_map[cid].metadata.get("section", "")).lower()
        for cid in ranked_cids[:k]
    )
    if has_top_obtaining:
        return ranked_cids[:k]

    page_rows = collection.get(where={"title": top_title}, include=["documents", "metadatas"])
    obtaining_cids: list[str] = []
    for cid, text, meta in zip(
        page_rows.get("ids", []),
        page_rows.get("documents", []),
        page_rows.get("metadatas", []),
    ):
        sec = str((meta or {}).get("section", "")).lower()
        if "obtaining" in sec:
            doc_map[cid] = Document(page_content=text, metadata=dict(meta or {}))
            dense_sim.setdefault(cid, 0.55)
            obtaining_cids.append(cid)

    if not obtaining_cids:
        return ranked_cids[:k]

    # Insert the top page's Obtaining chunk at rank 2 (right after the top hit) and keep k items
    updated = [ranked_cids[0]]
    for cid in obtaining_cids:
        if cid not in updated:
            updated.append(cid)
    for cid in ranked_cids[1:]:
        if cid not in updated:
            updated.append(cid)
    return updated[:k]


def retrieve_top_k(
    query: str,
    k: int = RETRIEVAL_TOP_K,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    model: SentenceTransformer | None = None,
    hydrate_tables: bool = True,
) -> list[tuple[Document, float]]:
    """
    Hybrid retrieval combining ChromaDB cosine similarity and SQLite FTS5 BM25
    via Reciprocal Rank Fusion (RRF), then hydrating KV-stored tables from SQLite.
    """
    embedder = model or load_embedding_model()
    collection = get_chroma_collection(
        chroma_path=chroma_path,
        collection_name=collection_name,
    )

    candidate_k = max(k * 6, 24)
    query_vec = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].tolist()

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    dense_ids = results.get("ids", [[]])[0]
    docs_list = results.get("documents", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]
    dists_list = results.get("distances", [[]])[0]

    doc_map: dict[str, Document] = {}
    dense_sim: dict[str, float] = {}
    rrf_scores: dict[str, float] = {}
    rrf_k = 60.0

    for rank, (cid, text, meta, dist) in enumerate(
        zip(dense_ids, docs_list, metas_list, dists_list), start=1
    ):
        doc_map[cid] = Document(page_content=text, metadata=dict(meta or {}))
        sim = 1.0 - float(dist)
        dense_sim[cid] = sim
        rrf_scores[cid] = 1.0 / (rrf_k + rank)

    fts_ids = _fts_search_ids(query, limit=candidate_k, db_path=db_path)
    missing_fts = [cid for cid in fts_ids if cid not in doc_map]
    if missing_fts:
        fetched = collection.get(ids=missing_fts, include=["documents", "metadatas"])
        for cid, text, meta in zip(
            fetched.get("ids", []),
            fetched.get("documents", []),
            fetched.get("metadatas", []),
        ):
            doc_map[cid] = Document(page_content=text, metadata=dict(meta or {}))

    for rank, cid in enumerate(fts_ids, start=1):
        if cid in doc_map:
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Apply domain-aware title & intent adjustments
    q_lower = query.lower()
    q_padded = f" {re.sub(r'[^a-z0-9]+', ' ', q_lower).strip()} "
    asks_for_skin = "skin" in q_lower or "cosmetic" in q_lower
    asks_how_to_get = any(
        w in q_lower for w in ("get", "craft", "obtain", "recipe", "unlock", "drop", "buy", "make")
    )

    for cid, doc in doc_map.items():
        title_lower = str(doc.metadata.get("title", "")).lower()
        section_lower = str(doc.metadata.get("section", "")).lower()
        title_padded = f" {re.sub(r'[^a-z0-9]+', ' ', title_lower).strip()} "

        # Exact whole-title phrase match inside the player's query (e.g. "bluetooth ring", "odger")
        if len(title_padded.strip()) >= 3 and title_padded in q_padded:
            rrf_scores[cid] += 0.025

        # Boost Obtaining/Crafting sections when player asks how to acquire an item
        if asks_how_to_get and any(
            sec in section_lower for sec in ("obtaining", "crafting", "recipe", "purchasing", "rewards")
        ):
            rrf_scores[cid] += 0.008

        # Down-rank cosmetic Skin pages unless the player explicitly asked about skins
        if not asks_for_skin and title_lower.endswith(" skin"):
            rrf_scores[cid] -= 0.015

    candidate_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
    ranked_cids = _ensure_top_page_obtaining(
        ranked_cids=candidate_cids,
        doc_map=doc_map,
        dense_sim=dense_sim,
        collection=collection,
        k=k,
        asks_how_to_get=asks_how_to_get,
    )

    raw_docs = [doc_map[c] for c in ranked_cids]
    # Preserve dense cosine similarity where available; assign 0.50 floor for pure FTS5 hits
    # so `min_score` gating in rag.py does not discard strong lexical matches.
    scores = [dense_sim.get(c, 0.50) for c in ranked_cids]

    final_docs = (
        resolve_table_chunks(raw_docs, db_path=db_path)
        if hydrate_tables
        else raw_docs
    )
    return list(zip(final_docs, scores))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ChromaDB + FTS5 hybrid index from cached Hypixel SkyBlock Wiki chunks."
    )
    parser.add_argument(
        "--db-path",
        default=DB_PATH,
        help=f"Path to SQLite database (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--chroma-path",
        default=CHROMA_PATH,
        help=f"Directory for ChromaDB persistence (default: {CHROMA_PATH}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional page limit for quick test runs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="SentenceTransformer encoding batch size (default: 128).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a test retrieval query instead of rebuilding the index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_TOP_K,
        help="Number of chunks to retrieve when using --query (default: 4).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.query:
        hits = retrieve_top_k(
            query=args.query,
            k=args.top_k,
            db_path=args.db_path,
            chroma_path=args.chroma_path,
            hydrate_tables=True,
        )
        print(f"\n[*] Top {len(hits)} hydrated results for: '{args.query}'\n")
        for rank, (doc, score) in enumerate(hits, start=1):
            print("=" * 80)
            print(
                f"RANK {rank} | Score: {score:.4f} | Title: {doc.metadata.get('title')} "
                f"| Section: {doc.metadata.get('section')} | is_table: {doc.metadata.get('is_table')}"
            )
            print("-" * 80)
            print(doc.page_content)
    else:
        build_vector_index(
            db_path=args.db_path,
            chroma_path=args.chroma_path,
            embed_batch_size=args.batch_size,
            limit=args.limit,
        )