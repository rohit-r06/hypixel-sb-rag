"""
Author: RR
Purpose: Decoupled retrieval (Hit@K, MRR, precision, context recall) and generation benchmark for hypixel-sb-rag.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypixel_sb_rag.index.embeddings import load_embedding_model, retrieve_top_k
from hypixel_sb_rag.query.rag import answer_query


def evaluate(dataset_path: str = "tests/eval_dataset.json", top_k: int = 4) -> None:
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    embed_model = load_embedding_model()

    positive_cases = 0
    hit_count = 0
    mrr_sum = 0.0
    context_pass = 0
    gen_pass = 0
    exclusion_pass = 0

    for case in cases:
        query = case["query"]
        should_answer = case.get("should_answer", True)
        expected_titles = {t.lower() for t in case.get("expected_titles", [])}
        excluded_titles = {t.lower() for t in case.get("excluded_titles", [])}
        expected_kws = [k.lower() for k in case.get("expected_keywords", [])]
        excluded_kws = [k.lower() for k in case.get("excluded_keywords", [])]
        strict_precision = bool(case.get("strict_title_precision", False))

        # 1. Pure Retrieval Pass
        hits = retrieve_top_k(query=query, k=top_k, model=embed_model, hydrate_tables=True)
        retrieved_titles = [doc.metadata.get("title", "").lower() for doc, _ in hits]
        combined_context = "\n".join(doc.page_content.lower() for doc, _ in hits)

        rank = next(
            (i for i, t in enumerate(retrieved_titles, start=1) if t in expected_titles),
            None,
        )
        if should_answer:
            positive_cases += 1
            is_hit = rank is not None
            if rank is not None:
                mrr_sum += 1.0 / rank
        else:
            is_hit = True

        if is_hit:
            hit_count += 1

        # Optional retrieval precision & distractor checks
        bad_titles_found = [t for t in retrieved_titles if t in excluded_titles]
        non_expected_found = (
            [t for t in retrieved_titles if expected_titles and t not in expected_titles]
            if strict_precision
            else []
        )
        retrieval_clean = not bad_titles_found and not non_expected_found

        has_ctx_kws = all(kw in combined_context for kw in expected_kws) if should_answer else True
        if has_ctx_kws:
            context_pass += 1

        # 2. End-to-End Generation Pass
        result = answer_query(raw_prompt=query, embed_model=embed_model, top_k=top_k)
        answer_lower = result["answer"].lower()
        has_ans_kws = all(kw in answer_lower for kw in expected_kws)
        if has_ans_kws:
            gen_pass += 1

        bad_kws_found = [kw for kw in excluded_kws if kw in answer_lower]
        answer_clean = not bad_kws_found

        is_clean = retrieval_clean and answer_clean
        if is_clean:
            exclusion_pass += 1

        status = "PASS" if (is_hit and has_ctx_kws and has_ans_kws and is_clean) else "FAIL"
        print(
            f"[{status}] {case['id']} | Hit@{top_k}: {is_hit} (rank={rank}) "
            f"| CtxKWs: {has_ctx_kws} | AnsKWs: {has_ans_kws} | Clean: {is_clean}"
        )
        if status == "FAIL":
            if bad_titles_found:
                print(f"       Excluded Titles Hit : {bad_titles_found}")
            if non_expected_found:
                print(f"       Strict Title Miss   : {non_expected_found}")
            if bad_kws_found:
                print(f"       Excluded Answer KWs : {bad_kws_found}")
            print(f"       Retrieved           : {[(d.metadata.get('title'), d.metadata.get('section'), round(s, 3)) for d, s in hits]}")
            print(f"       Answer              : {result['answer'].strip()}\n")

    n = len(cases)
    mrr = (mrr_sum / positive_cases) if positive_cases else 0.0
    print("=" * 75)
    print(
        f"SUMMARY ({n} cases) -> Hit@{top_k}: {hit_count}/{n} | MRR (pos): {mrr:.3f} "
        f"| Context Recall: {context_pass}/{n} | Gen Pass: {gen_pass}/{n} | Clean Pass: {exclusion_pass}/{n}"
    )


if __name__ == "__main__":
    evaluate()