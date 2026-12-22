"""
Author: RR
Purpose:
- Generate GPU-accelerated MiniLM embeddings enriched with 1-hop wiki link context
- Upsert chunks and metadata into a persistent local ChromaDB vector store
- Maintain a SQLite FTS5 index for exact title and SkyBlock jargon matching
- Provide hybrid RRF + 1-hop link-graph retrieval with white-box diagnostics
"""
import argparse
from collections import defaultdict
import random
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
    "hypixel", "skyblock", "minecraft", "wiki"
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
    reset: bool = False,
) -> chromadb.Collection:
    Path(chroma_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path)
    if reset:
        existing_names = {
            collection.name if hasattr(collection, "name") else str(collection)
            for collection in client.list_collections()
        }
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)
        return client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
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


# === 1-HOP LINK GRAPH ENRICHMENT ===
def _load_page_links_lookup(
    db_path: str = DB_PATH,
) -> tuple[dict[tuple[int, str], list[str]], dict[int, list[str]]]:
    """
    Load 1-hop outbound links from SQLite `page_links`, filtered to target titles
    that exist as canonical pages in `pages`.
    """
    section_links: dict[tuple[int, str], list[str]] = defaultdict(list)
    page_links_all: dict[int, list[str]] = defaultdict(list)

    with sqlite3.connect(db_path) as conn:
        has_links = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='page_links'"
        ).fetchone()
        if not has_links:
            return section_links, page_links_all

        valid_titles = {
            row[0].strip().lower(): row[0].strip()
            for row in conn.execute("SELECT title FROM pages").fetchall()
            if row[0]
        }

        rows = conn.execute(
            "SELECT from_page_id, section, to_title FROM page_links ORDER BY rowid"
        ).fetchall()

    seen_sec: set[tuple[int, str, str]] = set()
    seen_page: set[tuple[int, str]] = set()

    for from_pid, section, to_title in rows:
        pid = int(from_pid)
        canonical_target = valid_titles.get(str(to_title).strip().lower())
        if not canonical_target:
            continue

        sec_key = str(section or "").strip().lower()
        target_lower = canonical_target.lower()

        if (pid, sec_key, target_lower) not in seen_sec:
            seen_sec.add((pid, sec_key, target_lower))
            section_links[(pid, sec_key)].append(canonical_target)

        if (pid, target_lower) not in seen_page:
            seen_page.add((pid, target_lower))
            page_links_all[pid].append(canonical_target)

    return section_links, page_links_all


def _enrich_docs_with_link_context(
    docs: list[Document],
    db_path: str = DB_PATH,
    max_links_per_chunk: int = 8,
    max_total_chars: int = CHUNK_SIZE + 220,
) -> int:
    """
    Append section-matched 1-hop linked page titles to `doc.page_content` before
    MiniLM encoding and store `linked_titles` in ChromaDB primitive metadata.
    """
    section_links, page_links_all = _load_page_links_lookup(db_path=db_path)
    if not section_links and not page_links_all:
        for doc in docs:
            doc.metadata["linked_titles"] = ""
        return 0

    enriched_count = 0
    for doc in docs:
        pid = int(doc.metadata.get("page_id", 0))
        title = str(doc.metadata.get("title", "")).strip()
        section = str(doc.metadata.get("section", "")).strip()
        sec_lower = section.lower()

        candidates = list(section_links.get((pid, sec_lower), []))
        # Overview chunks map to lead links stored under `section == page_title`
        if not candidates and sec_lower == f"{title.lower()} - overview":
            candidates = list(section_links.get((pid, title.lower()), []))
        # Fallback for lead chunk if section headings differed
        if not candidates and int(doc.metadata.get("chunk_index", 0)) == 0:
            candidates = list(page_links_all.get(pid, []))

        if not candidates:
            doc.metadata["linked_titles"] = ""
            continue

        selected: list[str] = []
        base_len = len(doc.page_content)
        for target in candidates[:max_links_per_chunk]:
            trial = selected + [target]
            suffix = "\nLinked Pages: " + ", ".join(trial)
            if base_len + len(suffix) > max_total_chars:
                break
            selected = trial

        if selected:
            doc.page_content = f"{doc.page_content}\nLinked Pages: {', '.join(selected)}"
            doc.metadata["linked_titles"] = "|".join(selected)
            enriched_count += 1
        else:
            doc.metadata["linked_titles"] = ""

    return enriched_count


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
    upsert_batch_size: int = 512,
    limit: int | None = None,
) -> None:
    """
    Run the full ingestion-to-vector pipeline:
    1. Chunk cached wiki pages & persist oversized tables to SQLite `table_store`.
    2. Inject 1-hop `page_links` context into chunks so MiniLM and FTS5 encode graph edges.
    3. Encode all chunks with MiniLM, upsert to ChromaDB, prune stale IDs, and rebuild FTS5.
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

    enriched_count = _enrich_docs_with_link_context(
        docs,
        db_path=db_path,
        max_total_chars=chunk_size + 220,
    )
    print(f"[*] Enriched {enriched_count}/{len(docs)} chunks with 1-hop wiki link context.")

    model = load_embedding_model(model_name=model_name)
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

    if not np.isfinite(embeddings).all():
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

    collection = get_chroma_collection(
        chroma_path=chroma_path,
        collection_name=collection_name,
        reset=limit is None,
    )

    print(f"[*] Upserting {len(ids)} vectors into ChromaDB ('{chroma_path}/{collection_name}')...")
    for i in range(0, len(ids), upsert_batch_size):
        end = i + upsert_batch_size
        collection.upsert(
            ids=ids[i:end],
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )

    print(f"[*] Rebuilding SQLite FTS5 keyword index in '{db_path}'...")
    _rebuild_fts_index(docs, db_path=db_path)

    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 80)
    print(
        f"VECTOR + FTS5 INDEX COMPLETE in {elapsed:.1f}s | "
        f"Collection count: {collection.count()} chunks "
        f"(link-enriched: {enriched_count}, full rebuild: {limit is None})"
    )
    print("=" * 80)


def _expand_one_hop_links(
    ranked_seed_cids: list[str],
    doc_map: dict[str, Document],
    rrf_scores: dict[str, float],
    dense_sim: dict[str, float],
    query_vec: list[float],
    embedder: SentenceTransformer,
    collection: chromadb.Collection,
    db_path: str,
    max_seed_pages: int = 2,
    max_neighbors_per_seed: int = 2,
) -> dict[str, str]:
    """
    Expand top seed hits by 1 hop along `page_links`, pulling chunks from linked
    neighbour pages and scoring them via cosine similarity + decayed parent RRF.
    Returns a map `{chunk_id: provenance_description}`.
    """
    link_provenance: dict[str, str] = {}
    if not ranked_seed_cids:
        return link_provenance

    with sqlite3.connect(db_path) as conn:
        has_links = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='page_links'"
        ).fetchone()
        if not has_links:
            return link_provenance

        seen_seed_titles: set[str] = set()
        seed_entries: list[tuple[str, str, float]] = []
        for cid in ranked_seed_cids:
            meta = doc_map[cid].metadata
            title = str(meta.get("title", "")).strip()
            section = str(meta.get("section", "")).strip()
            if title and title.lower() not in seen_seed_titles:
                seen_seed_titles.add(title.lower())
                seed_entries.append((title, section, rrf_scores.get(cid, 0.015)))
            if len(seed_entries) >= max_seed_pages:
                break

        q_vec_np = np.asarray(query_vec, dtype=np.float32)

        for seed_title, seed_section, parent_rrf in seed_entries:
            edge_rows = conn.execute(
                """
                SELECT to_title, section, anchor_text
                FROM page_links
                WHERE from_title = ? COLLATE NOCASE
                """,
                (seed_title,),
            ).fetchall()
            if not edge_rows:
                continue

            # Prioritise links originating in the exact section of the retrieved seed chunk
            prioritised = sorted(
                edge_rows,
                key=lambda r: (
                    0 if str(r[1]).strip().lower() == seed_section.lower() else 1,
                    str(r[0]),
                ),
            )

            added_for_seed = 0
            for to_title, edge_sec, anchor_text in prioritised:
                target_title = str(to_title).strip()
                if not target_title or target_title.lower() in seen_seed_titles:
                    continue

                target_rows = collection.get(
                    where={"title": target_title},
                    include=["documents", "metadatas"],
                )
                t_ids = target_rows.get("ids", [])
                t_docs = target_rows.get("documents", [])
                t_metas = target_rows.get("metadatas", [])
                if not t_ids:
                    continue

                # Pick overview or obtaining chunk from the linked page
                best_idx = 0
                for idx_t, m in enumerate(t_metas):
                    sec_t = str((m or {}).get("section", "")).lower()
                    if "obtaining" in sec_t or int((m or {}).get("chunk_index", 99)) == 0:
                        best_idx = idx_t
                        break

                n_cid = t_ids[best_idx]
                n_text = t_docs[best_idx]
                n_meta = dict(t_metas[best_idx] or {})

                if n_cid not in doc_map:
                    doc_map[n_cid] = Document(page_content=n_text, metadata=n_meta)

                if n_cid not in dense_sim:
                    n_vec = embedder.encode(
                        [n_text],
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )[0]
                    dense_sim[n_cid] = float(np.dot(q_vec_np, n_vec))

                boosted_score = parent_rrf * 0.72 + max(0.0, dense_sim[n_cid]) * 0.015
                if boosted_score > rrf_scores.get(n_cid, 0.0):
                    rrf_scores[n_cid] = boosted_score

                anchor_note = f" via '{anchor_text}'" if anchor_text else ""
                link_provenance[n_cid] = f"1-hop from {seed_title} [{edge_sec}]{anchor_note}"
                added_for_seed += 1
                if added_for_seed >= max_neighbors_per_seed:
                    break

    return link_provenance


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

    _OBTAINING_SEC_TERMS = ("obtaining", "dark auction", "drop", "floor", "purchas", "shop", "milestone")

    has_top_obtaining = any(
        str(doc_map[cid].metadata.get("title", "")).lower() == top_title.lower()
        and any(t in str(doc_map[cid].metadata.get("section", "")).lower() for t in _OBTAINING_SEC_TERMS)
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
        if any(t in sec for t in _OBTAINING_SEC_TERMS):
            doc_map[cid] = Document(page_content=text, metadata=dict(meta or {}))
            dense_sim.setdefault(cid, 0.55)
            obtaining_cids.append(cid)


    if not obtaining_cids:
        return ranked_cids[:k]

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
    expand_links: bool = True,
) -> list[tuple[Document, float]]:
    """
    Hybrid retrieval combining ChromaDB cosine similarity, SQLite FTS5 BM25 via
    Reciprocal Rank Fusion (RRF), and 1-hop `page_links` graph expansion, then
    hydrating KV-stored tables from SQLite.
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
    fts_ranks: dict[str, int] = {}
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
            fts_ranks[cid] = rank
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

        q_lower = query.lower()
    q_padded = f" {re.sub(r'[^a-z0-9]+', ' ', q_lower).strip()} "
    asks_for_skin = "skin" in q_lower or "cosmetic" in q_lower
    asks_how_to_get = any(
        w in q_lower for w in ("get", "craft", "obtain", "recipe", "unlock", "drop", "buy", "make")
    )
    asks_definition = bool(
        re.match(r"^\s*(?:what\s+is|what\s+does|who\s+is|where\s+is)\b", q_lower)
    )

    for cid, doc in doc_map.items():
        title_lower = str(doc.metadata.get("title", "")).lower()
        section_lower = str(doc.metadata.get("section", "")).lower()
        section_path_lower = str(doc.metadata.get("section_path", section_lower)).lower()
        chunk_role = str(doc.metadata.get("chunk_role", "")).lower()
        table_kind = str(doc.metadata.get("table_kind", "")).lower()
        title_clean = re.sub(r"[^a-z0-9]+", " ", title_lower).strip()
        title_padded = f" {title_clean} "

        # Longer exact title matches beat shorter prefixes (e.g. 'Pigman Sword' > 'Pigman')
        if len(title_clean) >= 3 and title_padded in q_padded:
            word_count = len(title_clean.split())
            rrf_scores[cid] += 0.020 + 0.008 * word_count

        if asks_definition and int(doc.metadata.get("chunk_index", 99)) == 0:
            rrf_scores[cid] += 0.012

        if asks_how_to_get:
            if chunk_role in ("obtaining_craft", "obtaining_other") or any(
                sec in section_path_lower for sec in ("obtaining", "crafting", "recipe", "purchasing", "rewards")
            ):
                rrf_scores[cid] += 0.010
            if table_kind == "stats_scaling":
                rrf_scores[cid] -= 0.008

        if not asks_for_skin and title_lower.endswith(" skin"):
            rrf_scores[cid] -= 0.015


    initial_ranked = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
    link_provenance: dict[str, str] = {}
    if expand_links:
        link_provenance = _expand_one_hop_links(
            ranked_seed_cids=initial_ranked,
            doc_map=doc_map,
            rrf_scores=rrf_scores,
            dense_sim=dense_sim,
            query_vec=query_vec,
            embedder=embedder,
            collection=collection,
            db_path=db_path,
        )

    candidate_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
    ranked_cids = _ensure_top_page_obtaining(
        ranked_cids=candidate_cids,
        doc_map=doc_map,
        dense_sim=dense_sim,
        collection=collection,
        k=k,
        asks_how_to_get=asks_how_to_get,
    )

    raw_docs: list[Document] = []
    for cid in ranked_cids:
        doc = doc_map[cid]
        trace_parts = []
        if cid in dense_sim:
            trace_parts.append(f"cos={dense_sim[cid]:.3f}")
        if cid in fts_ranks:
            trace_parts.append(f"fts=#{fts_ranks[cid]}")
        if cid in link_provenance:
            trace_parts.append(link_provenance[cid])
        doc.metadata["retrieval_trace"] = " | ".join(trace_parts) if trace_parts else "hybrid"
        raw_docs.append(doc)

    scores = [dense_sim.get(c, 0.50) for c in ranked_cids]

    final_docs = (
        resolve_table_chunks(raw_docs, db_path=db_path)
        if hydrate_tables
        else raw_docs
    )
    return list(zip(final_docs, scores))


# === WHITE-BOX EMBEDDING & LINK DIAGNOSTICS ===
def diagnose_link_embeddings(
    title: str,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    model: SentenceTransformer | None = None,
    sample_negatives: int = 20,
) -> None:
    """
    White-box audit of MiniLM embeddings for `title`:
    1. Measures mean cosine similarity to 1-hop linked `page_links` neighbours vs.
       random unlinked pages (separation margin).
    2. Runs token occlusion by stripping `Linked Pages: ...` from the chunk text and
       measuring the exact cosine similarity delta (Δ cos) per linked neighbour.
    """
    embedder = model or load_embedding_model()
    collection = get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)

    seed_rows = collection.get(where={"title": title}, include=["documents", "metadatas"])
    seed_docs = seed_rows.get("documents", [])
    seed_metas = seed_rows.get("metadatas", [])
    if not seed_docs:
        print(f"[!] Page '{title}' not found in ChromaDB collection '{collection_name}'.")
        return

    with sqlite3.connect(db_path) as conn:
        edge_rows = conn.execute(
            """
            SELECT DISTINCT to_title, section, anchor_text
            FROM page_links
            WHERE from_title = ? COLLATE NOCASE
            """,
            (title,),
        ).fetchall()

    linked_targets: dict[str, tuple[str, str]] = {}
    for to_title, sec, anchor in edge_rows:
        t_clean = str(to_title).strip()
        if t_clean and t_clean.lower() != title.lower() and t_clean not in linked_targets:
            linked_targets[t_clean] = (str(sec or ""), str(anchor or ""))

    neighbour_texts: dict[str, str] = {}
    for target in linked_targets:
        n_rows = collection.get(where={"title": target}, include=["documents", "metadatas"])
        n_docs = n_rows.get("documents", [])
        n_metas = n_rows.get("metadatas", [])
        if not n_docs:
            continue
        best_idx = 0
        for idx_n, m in enumerate(n_metas):
            if int((m or {}).get("chunk_index", 99)) == 0:
                best_idx = idx_n
                break
        neighbour_texts[target] = n_docs[best_idx]

    if not neighbour_texts:
        print(f"[!] No indexed 1-hop neighbours found for '{title}' (raw edges: {len(linked_targets)}).")
        return

    # Sample random unlinked pages as a negative baseline
    all_meta_rows = collection.get(where={"chunk_index": 0}, include=["documents", "metadatas"]).get(
        "metadatas", []
    )
    all_doc_rows = collection.get(where={"chunk_index": 0}, include=["documents"]).get("documents", [])
    excluded_lower = {title.lower()} | {t.lower() for t in neighbour_texts}
    unlinked_pool = [
        (str(m.get("title", "")), d)
        for m, d in zip(all_meta_rows, all_doc_rows)
        if str((m or {}).get("title", "")).lower() not in excluded_lower
    ]
    rng = random.Random(42)
    negatives = rng.sample(unlinked_pool, min(sample_negatives, len(unlinked_pool)))

    # Occlude the `Linked Pages:` suffix to isolate the embedding shift caused by href links
    occluded_seed_docs = [
        re.sub(r"\nLinked Pages:[^\n]*$", "", d).strip() for d in seed_docs
    ]

    seed_vecs_with = embedder.encode(seed_docs, convert_to_numpy=True, normalize_embeddings=True)
    seed_vecs_without = embedder.encode(
        occluded_seed_docs, convert_to_numpy=True, normalize_embeddings=True
    )

    target_names = list(neighbour_texts.keys())
    target_vecs = embedder.encode(
        [neighbour_texts[t] for t in target_names],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    sim_matrix_with = np.matmul(target_vecs, seed_vecs_with.T)
    sim_matrix_without = np.matmul(target_vecs, seed_vecs_without.T)

    best_with = sim_matrix_with.max(axis=1)
    best_without = sim_matrix_without.max(axis=1)
    deltas = best_with - best_without

    neg_mean = 0.0
    if negatives:
        neg_vecs = embedder.encode(
            [d for _, d in negatives],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        neg_sims = np.matmul(neg_vecs, seed_vecs_with.T).max(axis=1)
        neg_mean = float(neg_sims.mean())

    print("=" * 84)
    print(f"MINILM LINK ALIGNMENT & OCCLUSION AUDIT: '{title}' ({len(seed_docs)} chunks)")
    print(f"Indexed 1-hop neighbours: {len(target_names)} | Unlinked control sample: {len(negatives)}")
    print("-" * 84)
    print(f"Mean max-cosine to 1-hop linked pages (WITH link context)    : {best_with.mean():.4f}")
    print(f"Mean max-cosine to 1-hop linked pages (WITHOUT link context) : {best_without.mean():.4f}")
    print(f"Mean token-occlusion lift (Δ cos from Linked Pages suffix)   : {deltas.mean():+.4f}")
    print(f"Mean max-cosine to random unlinked pages (control baseline)  : {neg_mean:.4f}")
    print(f"Linked vs. Unlinked separation margin                        : {best_with.mean() - neg_mean:+.4f}")
    print("-" * 84)
    print(f"{'1-Hop Linked Target':<32} | {'With':>6} | {'NoLink':>6} | {'Δ cos':>7} | Source Section")
    print("-" * 84)

    ranked_indices = np.argsort(-best_with)
    for idx in ranked_indices[:15]:
        t_name = target_names[idx]
        sec_src, _ = linked_targets[t_name]
        print(
            f"{t_name[:32]:<32} | {best_with[idx]:6.4f} | {best_without[idx]:6.4f} | "
            f"{deltas[idx]:+7.4f} | {sec_src}"
        )
    print("=" * 84)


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
        default=256,
        help="SentenceTransformer encoding batch size (default: 256).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a test retrieval query instead of rebuilding the index.",
    )
    parser.add_argument(
        "--diagnose-links",
        type=str,
        default=None,
        help="Run white-box cosine alignment & token-occlusion audit on a wiki page title.",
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

    if args.diagnose_links:
        diagnose_link_embeddings(
            title=args.diagnose_links,
            db_path=args.db_path,
            chroma_path=args.chroma_path,
        )
    elif args.query:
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
                f"| Section: {doc.metadata.get('section')} | Trace: {doc.metadata.get('retrieval_trace')}"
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
