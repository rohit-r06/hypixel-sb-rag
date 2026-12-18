"""
Author: RR
Purpose:
- Route evaluation cases to the running FastAPI /ask server (zero duplicate model loading)
- Measure positive Hit@K, MRR, section/role cleanliness, keyword recall, format hygiene,
  refusal accuracy (false positives vs false negatives), and per-category latency
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REFUSAL_CORE = "don't have enough information"
_PIPE_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|.*\|\s*$", re.MULTILINE)


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = Request(url, method="GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _check_any_of_groups(text_lower: str, groups: list[list[str]]) -> tuple[bool, list[list[str]]]:
    missing_groups: list[list[str]] = []
    for group in groups:
        if not any(opt.lower() in text_lower for opt in group):
            missing_groups.append(group)
    return not missing_groups, missing_groups


def evaluate(
    dataset_path: str = "tests/eval_dataset.json",
    base_url: str = "http://127.0.0.1:8000",
    top_k: int = 4,
    timeout: float = 60.0,
    slash_ask: bool = True,
    category_filter: str | None = None,
    fail_only: bool = False,
    report_out: str | None = None,
) -> None:
    base = base_url.rstrip("/")
    health_url = f"{base}/health"
    ask_url = f"{base}/ask"

    # Preflight check against the FastAPI server
    try:
        health = _http_get_json(health_url, timeout=10.0)
        print(
            f"[*] Connected to {base} | status={health.get('status')} "
            f"| llm_model={health.get('llm_model')} | top_k={top_k}"
        )
    except (URLError, HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[!] Cannot reach FastAPI server at {health_url}: {exc}")
        print("[!] Start the server first (e.g. `python3 src/hypixel_sb_rag/query/rag.py --serve`).")
        sys.exit(1)

    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if category_filter:
        cases = [c for c in cases if c.get("category", "").lower() == category_filter.lower()]
        if not cases:
            print(f"[!] No evaluation cases matched category '{category_filter}'.")
            sys.exit(1)

    print(f"[*] Running {len(cases)} evaluation case(s) from '{dataset_path}'...\n")

    positive_cases = 0
    negative_cases = 0
    hit_count = 0
    mrr_sum = 0.0
    ctx_scored = 0
    ctx_pass = 0
    gen_pass = 0
    clean_pass = 0
    format_pass = 0
    false_positives = 0
    false_negatives = 0
    overall_pass = 0
    request_errors = 0

    latencies_ms: list[float] = []
    category_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    detailed_results: list[dict[str, Any]] = []

    wall_start = time.perf_counter()

    for idx, case in enumerate(cases, start=1):
        case_id = case["id"]
        category = case.get("category", "uncategorised")
        raw_query = case["query"]
        prompt = f"/ask {raw_query}" if slash_ask and not raw_query.lstrip().lower().startswith("/ask") else raw_query
        should_answer = bool(case.get("should_answer", True))

        expected_titles = {t.strip().lower() for t in case.get("expected_titles", [])}
        excluded_titles = {t.strip().lower() for t in case.get("excluded_titles", [])}
        expected_sections = [s.strip().lower() for s in case.get("expected_sections", [])]
        excluded_sections = [s.strip().lower() for s in case.get("excluded_sections", [])]
        expected_kws = [k.lower() for k in case.get("expected_keywords", [])]
        any_of_groups = case.get("any_of_keywords", [])
        excluded_kws = [k.lower() for k in case.get("excluded_keywords", [])]
        strict_precision = bool(case.get("strict_title_precision", False))
        expect_table = case.get("expect_table")

        category_stats[category]["total"] += 1

        try:
            resp = _http_post_json(
                ask_url,
                payload={"prompt": prompt, "top_k": top_k},
                timeout=timeout,
            )
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            request_errors += 1
            print(f"[ERR ] ({idx}/{len(cases)}) {case_id} [{category}] | HTTP error: {exc}")
            detailed_results.append(
                {
                    "id": case_id,
                    "category": category,
                    "status": "ERROR",
                    "error": str(exc),
                }
            )
            continue

        answer = str(resp.get("answer", "")).strip()
        answer_lower = answer.lower()
        sources = resp.get("sources", []) or []
        latency_ms = float(resp.get("latency_ms", 0))
        latencies_ms.append(latency_ms)

        retrieved_titles = [str(s.get("title", "")).strip().lower() for s in sources]
        retrieved_sections = [str(s.get("section", "")).strip().lower() for s in sources]

        # 1. Retrieval Title / Section Checks (from FastAPI `sources`)
        rank = next(
            (i for i, t in enumerate(retrieved_titles, start=1) if t in expected_titles),
            None,
        )
        if should_answer:
            positive_cases += 1
            is_hit = (rank is not None) if expected_titles else True
            if rank is not None:
                mrr_sum += 1.0 / rank
            if is_hit:
                hit_count += 1
        else:
            negative_cases += 1
            is_hit = True

        bad_titles_found = [t for t in retrieved_titles if t in excluded_titles]
        non_expected_found = (
            [t for t in retrieved_titles if expected_titles and t not in expected_titles]
            if strict_precision
            else []
        )
        missing_sections = (
            [sec for sec in expected_sections if not any(sec in rs for rs in retrieved_sections)]
            if expected_sections
            else []
        )
        bad_sections_found = [
            rs
            for rs in retrieved_sections
            if any(bad in rs for bad in excluded_sections)
        ]
        table_flag_ok = (
            True
            if expect_table is None
            else (any(bool(s.get("is_table")) for s in sources) == bool(expect_table))
        )
        retrieval_clean = (
            not bad_titles_found
            and not non_expected_found
            and not missing_sections
            and not bad_sections_found
            and table_flag_ok
        )

        # 2. Optional Context Recall (only scored if server returns chunk text in `sources`)
        chunk_texts = [
            str(s.get("page_content") or s.get("content") or "")
            for s in sources
        ]
        if any(chunk_texts):
            combined_ctx = "\n".join(chunk_texts).lower()
            ctx_scored += 1
            has_ctx_kws = (
                (
                    all(kw in combined_ctx for kw in expected_kws)
                    and _check_any_of_groups(combined_ctx, any_of_groups)[0]
                )
                if should_answer
                else True
            )
            if has_ctx_kws:
                ctx_pass += 1
            ctx_label = str(has_ctx_kws)
        else:
            has_ctx_kws = True
            ctx_label = "N/A"

        # 3. Generation, Refusal & Format Hygiene Checks
        has_refusal = REFUSAL_CORE in answer_lower
        missing_kws = [kw for kw in expected_kws if kw not in answer_lower]
        any_of_ok, missing_any_of = _check_any_of_groups(answer_lower, any_of_groups)
        bad_kws_found = [kw for kw in excluded_kws if kw in answer_lower]
        has_pipe_table = bool(_PIPE_TABLE_ROW_RE.search(answer))

        if should_answer:
            if has_refusal:
                false_negatives += 1
            has_ans_kws = (not missing_kws) and any_of_ok and (not has_refusal)
            refusal_clean = not has_refusal
        else:
            # Negative case must return ONLY the refusal phrase (no partial hallucination)
            is_clean_refusal = has_refusal and len(answer.split()) <= 18
            if not is_clean_refusal:
                false_positives += 1
            has_ans_kws = (not missing_kws) and is_clean_refusal
            refusal_clean = is_clean_refusal

        if has_ans_kws:
            gen_pass += 1

        format_ok = not has_pipe_table
        if format_ok:
            format_pass += 1

        answer_clean = (not bad_kws_found) and refusal_clean and format_ok
        is_clean = retrieval_clean and answer_clean
        if is_clean:
            clean_pass += 1

        passed = is_hit and has_ctx_kws and has_ans_kws and is_clean
        if passed:
            overall_pass += 1
            category_stats[category]["passed"] += 1

        status = "PASS" if passed else "FAIL"
        if not fail_only or not passed:
            rank_str = f"rank={rank}" if should_answer else "neg"
            print(
                f"[{status}] ({idx}/{len(cases)}) {case_id} [{category}] "
                f"| Hit@{top_k}: {is_hit} ({rank_str}) "
                f"| CtxKWs: {ctx_label} | AnsKWs: {has_ans_kws} | Clean: {is_clean} "
                f"| {int(latency_ms)}ms"
            )
            if not passed:
                if bad_titles_found:
                    print(f"       Excluded Titles Hit   : {bad_titles_found}")
                if non_expected_found:
                    print(f"       Strict Title Miss     : {non_expected_found}")
                if missing_sections:
                    print(f"       Missing Sections      : {missing_sections}")
                if bad_sections_found:
                    print(f"       Excluded Sections Hit : {bad_sections_found}")
                if not table_flag_ok:
                    print(f"       Table Flag Mismatch   : expect_table={expect_table}")
                if missing_kws:
                    print(f"       Missing Answer KWs    : {missing_kws}")
                if missing_any_of:
                    print(f"       Missing Any-Of Groups : {missing_any_of}")
                if bad_kws_found:
                    print(f"       Excluded Answer KWs   : {bad_kws_found}")
                if has_pipe_table:
                    print("       Format Violation      : raw Markdown pipe table leaked")
                if should_answer and has_refusal:
                    print("       False Negative        : refused a valid SkyBlock query")
                if not should_answer and not refusal_clean:
                    print(
                        f"       False Positive        : expected clean refusal "
                        f"(has_refusal={has_refusal}, words={len(answer.split())})"
                    )
                print(
                    f"       Sources ({len(sources)})          : "
                    f"{[(s.get('title'), s.get('section'), s.get('score'), s.get('is_table')) for s in sources]}"
                )
                print(f"       Answer                : {answer}\n")

        detailed_results.append(
            {
                "id": case_id,
                "category": category,
                "should_answer": should_answer,
                "status": status,
                "latency_ms": latency_ms,
                "hit": is_hit,
                "rank": rank,
                "ans_kws_ok": has_ans_kws,
                "clean": is_clean,
                "format_ok": format_ok,
                "missing_kws": missing_kws,
                "missing_any_of": missing_any_of,
                "bad_kws": bad_kws_found,
                "bad_titles": bad_titles_found,
                "bad_sections": bad_sections_found,
                "missing_sections": missing_sections,
                "sources": sources,
                "answer": answer,
            }
        )

    wall_s = time.perf_counter() - wall_start
    n = len(cases)
    mrr = (mrr_sum / positive_cases) if positive_cases else 0.0
    avg_ms = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    p50_ms = _percentile(latencies_ms, 50)
    p95_ms = _percentile(latencies_ms, 95)
    max_ms = max(latencies_ms) if latencies_ms else 0.0
    ctx_summary = f"{ctx_pass}/{ctx_scored}" if ctx_scored else "N/A (no chunk text in /ask)"

    print("=" * 84)
    print(f"SUMMARY ({n} cases | {positive_cases} pos, {negative_cases} neg | {request_errors} HTTP err) in {wall_s:.1f}s")
    print(
        f"  Overall Pass  : {overall_pass}/{n} ({(overall_pass / n * 100):.1f}%)\n"
        f"  Hit@{top_k} (pos)   : {hit_count}/{positive_cases} | MRR (pos): {mrr:.3f}\n"
        f"  Context Recall: {ctx_summary}\n"
        f"  Gen Pass      : {gen_pass}/{n} | Clean Pass: {clean_pass}/{n} | Format OK: {format_pass}/{n}\n"
        f"  False Pos     : {false_positives}/{negative_cases} | False Neg: {false_negatives}/{positive_cases}\n"
        f"  Latency (ms)  : avg={avg_ms:.0f} | p50={p50_ms:.0f} | p95={p95_ms:.0f} | max={max_ms:.0f}"
    )
    print("-" * 84)
    print("PER-CATEGORY BREAKDOWN:")
    for cat in sorted(category_stats):
        st = category_stats[cat]
        print(f"  {cat:<20}: {st['passed']:>2}/{st['total']:<2}")
    print("=" * 84)

    if report_out:
        out_path = Path(report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "summary": {
                        "total": n,
                        "positive": positive_cases,
                        "negative": negative_cases,
                        "overall_pass": overall_pass,
                        "hit_at_k": hit_count,
                        "mrr": round(mrr, 4),
                        "gen_pass": gen_pass,
                        "clean_pass": clean_pass,
                        "format_pass": format_pass,
                        "false_positives": false_positives,
                        "false_negatives": false_negatives,
                        "avg_latency_ms": round(avg_ms, 1),
                        "p95_latency_ms": round(p95_ms, 1),
                        "request_errors": request_errors,
                    },
                    "results": detailed_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[*] Saved detailed evaluation report to '{out_path}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate hypixel-sb-rag via the running FastAPI /ask endpoint."
    )
    parser.add_argument(
        "--dataset",
        default="tests/eval_dataset.json",
        help="Path to evaluation dataset JSON (default: tests/eval_dataset.json).",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL of the FastAPI server (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks requested from /ask (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Send queries without prepending '/ask '.",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Run only cases matching a single category.",
    )
    parser.add_argument(
        "--fail-only",
        action="store_true",
        help="Print only failing cases (plus the summary).",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional path to save full JSON evaluation results.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    evaluate(
        dataset_path=cli_args.dataset,
        base_url=cli_args.url,
        top_k=cli_args.top_k,
        timeout=cli_args.timeout,
        slash_ask=not cli_args.raw_prompt,
        category_filter=cli_args.category,
        fail_only=cli_args.fail_only,
        report_out=cli_args.report_out,
    )
