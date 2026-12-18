"""
Author: RR
Python Version: 3.10.12
Purpose:
- TEST for the following characteristics
    - Ingest SkyBlock data through the MediaWiki API
    - Cache raw HTML in SQLite before parsing
    - Format and clean data so that it is ready to be chunked
- Testing is performed through checking individual functionality and ensuring functionality is preserved across all parsing
"""
import logging
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from hypixel_sb_rag.ingest import scraper


class MockResponse:
    def __init__(self, status_code=200, payload=None, text="", headers=None, url="https://example.test"):
        self.status_code = status_code
        self.payload = payload
        self.text = text
        self.headers = headers or {}
        self.url = url

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def raw_page(title="Test Page", html=None, page_id=42, revid=7):
    return {
        "page_id": page_id,
        "title": title,
        "revid": revid,
        "raw_html": html if html is not None else "<p>This is substantive article content.</p>",
    }


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tempdir.name) / "cache.db")

    def tearDown(self):
        self.tempdir.cleanup()

    def test_init_db_creates_schema_and_index(self):
        scraper.init_db(self.db_path)
        with sqlite3.connect(self.db_path) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='pages'"
            ).fetchone()
            indexes = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_pages_title'"
            ).fetchone()
        self.assertIsNotNone(tables)
        self.assertIsNotNone(indexes)

    def test_save_and_get_cached_page(self):
        scraper.save_raw_page(1, "Gemstone", 12, "<p>Hello</p>", self.db_path)
        cached = scraper.get_cached_page("Gemstone", self.db_path)
        self.assertEqual(cached["page_id"], 1)
        self.assertEqual(cached["title"], "Gemstone")
        self.assertEqual(cached["revid"], 12)
        self.assertEqual(cached["raw_html"], "<p>Hello</p>")

    def test_get_cached_page_normalizes_underscores(self):
        scraper.save_raw_page(1, "Gemstone Guide", 12, "<p>Hello</p>", self.db_path)
        self.assertIsNotNone(scraper.get_cached_page("Gemstone_Guide", self.db_path))

    def test_get_cached_page_accepts_existing_connection(self):
        scraper.init_db(self.db_path)
        scraper.save_raw_page(1, "Gemstone", 12, "<p>Hello</p>", self.db_path)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cached = scraper.get_cached_page("Gemstone", self.db_path, conn=conn)
        self.assertEqual(cached["raw_html"], "<p>Hello</p>")

    def test_save_raw_page_upserts_existing_page_id(self):
        scraper.save_raw_page(1, "Old", 10, "<p>Old</p>", self.db_path)
        scraper.save_raw_page(1, "New", 11, "<p>New</p>", self.db_path)
        cached = scraper.get_cached_page("New", self.db_path)
        self.assertEqual(cached["revid"], 11)
        self.assertEqual(cached["raw_html"], "<p>New</p>")

    def test_get_all_db_titles_filters_limit_and_seed(self):
        for page_id, title in enumerate(("Alpha", "Changelog", "Beta", "Admin Page"), 1):
            scraper.save_raw_page(page_id, title, page_id, "<p>x</p>", self.db_path)
        self.assertEqual(
            scraper.get_all_db_titles(self.db_path),
            ["Alpha", "Beta"],
        )
        self.assertEqual(scraper.get_all_db_titles(self.db_path, limit=1, seed=3), ["Alpha"])

    def test_get_all_db_titles_seed_stays_deterministic(self):
        for page_id in range(1, 8):
            scraper.save_raw_page(page_id, f"Page {page_id}", page_id, "<p>x</p>", self.db_path)
        first = scraper.get_all_db_titles(self.db_path, limit=3, seed=99)
        second = scraper.get_all_db_titles(self.db_path, limit=3, seed=99)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)


class TextHelperTests(unittest.TestCase):
    def test_split_long_prose_keeps_short_text(self):
        self.assertEqual(scraper._split_long_prose("A short paragraph."), ["A short paragraph."])

    def test_split_long_prose_splits_at_sentences_and_protects_abbreviation(self):
        text = "For e.g. test: " + "This is a sentence. " * 12
        chunks = scraper._split_long_prose(text, max_len=100)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 or "e.g." in chunk for chunk in chunks))

    def test_split_long_prose_returns_unsplittable_text(self):
        text = "x" * 600
        self.assertEqual(scraper._split_long_prose(text), [text])

    def test_strip_empty_markdown_headings_removes_empty_section(self):
        lines = ["# Test", "## Empty", "## Valid", "Body text"]
        cleaned = scraper._strip_empty_markdown_headings(lines)
        self.assertNotIn("## Empty", cleaned)
        self.assertIn("## Valid", cleaned)

    def test_strip_empty_markdown_headings_keeps_empty_heading_with_child_heading(self):
        lines = ["# Test", "## Parent", "### Child", "Body"]
        cleaned = scraper._strip_empty_markdown_headings(lines)
        self.assertIn("## Parent", cleaned)


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tempdir.name) / "cache.db")

    def tearDown(self):
        self.tempdir.cleanup()

    def test_fetch_raw_page_uses_cache_by_default(self):
        scraper.save_raw_page(1, "Gemstone", 12, "<p>Cached</p>", self.db_path)
        result = scraper.fetch_raw_page("Gemstone", db_path=self.db_path)
        self.assertEqual(result["raw_html"], "<p>Cached</p>")

    def test_fetch_raw_page_force_refresh_bypasses_cache(self):
        scraper.save_raw_page(1, "Gemstone", 12, "<p>Cached</p>", self.db_path)
        session = Mock()
        session.get.return_value = MockResponse(payload={
            "parse": {
                "pageid": 2,
                "title": "Gemstone",
                "revid": 20,
                "text": {"*": "<p>Fresh</p>"},
            }
        })
        with patch.object(scraper, "_api_get_with_backoff", return_value=session.get.return_value):
            result = scraper.fetch_raw_page(
                "Gemstone", db_path=self.db_path, force_refresh=True, session=session
            )
        self.assertEqual(result["revid"], 20)
        self.assertEqual(result["raw_html"], "<p>Fresh</p>")

    def test_fetch_raw_page_returns_cache_flag(self):
        scraper.save_raw_page(1, "Gemstone", 12, "<p>Cached</p>", self.db_path)
        result, from_cache = scraper.fetch_raw_page(
            "Gemstone", db_path=self.db_path, return_cache_flag=True
        )
        self.assertTrue(from_cache)
        self.assertEqual(result["title"], "Gemstone")

    def test_fetch_raw_page_handles_http_error(self):
        session = Mock()
        response = MockResponse(status_code=500, text="Server failed", url="https://wiki.test")
        with patch.object(scraper, "_api_get_with_backoff", return_value=response):
            result = scraper.fetch_raw_page("Bad", db_path=self.db_path, force_refresh=True, session=session)
        self.assertIsNone(result)

    def test_fetch_raw_page_handles_json_error(self):
        session = Mock()
        response = MockResponse(
            payload=scraper.requests.exceptions.JSONDecodeError("bad", "body", 0)
        )
        with patch.object(scraper, "_api_get_with_backoff", return_value=response):
            result = scraper.fetch_raw_page("Bad", db_path=self.db_path, force_refresh=True, session=session)
        self.assertIsNone(result)

    def test_fetch_raw_page_handles_api_error(self):
        session = Mock()
        response = MockResponse(payload={"error": {"info": "Missing page"}})
        with patch.object(scraper, "_api_get_with_backoff", return_value=response):
            result, from_cache = scraper.fetch_raw_page(
                "Missing",
                db_path=self.db_path,
                force_refresh=True,
                session=session,
                return_cache_flag=True,
            )
        self.assertIsNone(result)
        self.assertFalse(from_cache)


class ParsingTests(unittest.TestCase):
    def test_parse_raw_html_returns_expected_metadata_and_url(self):
        result = scraper.parse_raw_html(raw_page(
            title="Test Page",
            html="<h2>Overview</h2><p>This page contains enough substantive article text for parsing and ingestion.</p>",
        ), min_content_chars=20)
        self.assertEqual(result["page_id"], 42)
        self.assertEqual(result["revid"], 7)
        self.assertIn("Test_Page", result["url"])
        self.assertIn("Test Page - Overview", result["content"])

    def test_parse_raw_html_falls_back_to_html_parser(self):
        page = raw_page(html="<p>This page contains substantive article text for parsing and ingestion.</p>")
        real_beautiful_soup = scraper.BeautifulSoup

        def fail_lxml_then_parse(html, parser):
            if parser == "lxml":
                raise ValueError("lxml parser failed")
            return real_beautiful_soup(html, parser)

        with patch.object(scraper, "BeautifulSoup", side_effect=fail_lxml_then_parse):
            result = scraper.parse_raw_html(page, min_content_chars=20)

        self.assertIn("substantive article text", result["content"])

    def test_parse_raw_html_returns_none_for_ignored_title(self):
        self.assertIsNone(scraper.parse_raw_html(raw_page(title="Changelog/2026")))

    def test_parse_raw_html_rejects_candidate_for_deletion(self):
        html = "<p>This candidate for deletion article contains enough words for an otherwise valid page.</p>"
        self.assertIsNone(scraper.parse_raw_html(raw_page(html=html), min_content_chars=1))

    def test_parse_raw_html_rejects_wip_banner(self):
        html = '<div class="stub">This article is a stub and not ready for use.</div><p>Some body text.</p>'
        self.assertIsNone(scraper.parse_raw_html(raw_page(html=html), min_content_chars=1))

    def test_parse_raw_html_rejects_too_little_substantive_content(self):
        result = scraper.parse_raw_html(
            raw_page(html="<p>tiny text</p><h2>Only a heading</h2>"),
            min_content_chars=150,
        )
        self.assertIsNone(result)

    def test_parse_raw_html_removes_noise_and_formats_dialogue(self):
        html = """
        <style>.noise { display: none }</style>
        <div class="toc">Contents</div>
        <div class="mcdialogue">
          <div class="mcdialogue-line">NPC: Hello there.</div>
        </div>
        <p>This is meaningful article content with more than enough detail.</p>
        """
        result = scraper.parse_raw_html(raw_page(html=html), min_content_chars=20)
        self.assertIn("> NPC: Hello there.", result["content"])
        self.assertNotIn("Contents", result["content"])
        self.assertNotIn(".noise", result["content"])

    def test_parse_raw_html_formats_infobox(self):
        html = """
        <div class="portable-infobox">
          <div class="infobox-row-container">
            <div class="infobox-row-label">Type</div>
            <div class="infobox-row-value">Sword</div>
          </div>
        </div>
        <p>This is meaningful article content that describes the item in detail.</p>
        """
        result = scraper.parse_raw_html(raw_page(title="Test Sword", html=html), min_content_chars=20)
        self.assertIn("### Infobox Summary", result["content"])
        self.assertIn("**Type:** Sword", result["content"])

    def test_parse_raw_html_formats_table_and_escapes_pipes(self):
        html = """
        <table>
          <tr><th>Name</th><th>Value</th></tr>
          <tr><td>A|B</td><td>10</td></tr>
        </table>
        <p>This table belongs to a detailed article with enough body text.</p>
        """
        result = scraper.parse_raw_html(raw_page(html=html), min_content_chars=20)
        self.assertIn("| Name | Value |", result["content"])
        self.assertIn("A\\|B", result["content"])

    def test_parse_raw_html_converts_latex_annotation(self):
        html = """
        <span class="mwe-math-element"><annotation encoding="application/x-tex">\\frac{a}{b} \\times c</annotation></span>
        <p>This article explains the formula and has enough useful prose.</p>
        """
        result = scraper.parse_raw_html(raw_page(html=html), min_content_chars=20)
        self.assertIn("({a} / {b}) × c", result["content"])

    def test_parse_raw_html_propagates_parse_errors_as_runtime_error(self):
        page = raw_page(html="<p>Valid text</p>")
        with patch.object(scraper, "BeautifulSoup", side_effect=ValueError("broken parser")):
            with self.assertRaisesRegex(RuntimeError, "PARSE_FAILED"):
                scraper.parse_raw_html(page)


class SmokeTestTests(unittest.TestCase):
    def setUp(self):
        self.logger = logging.Logger("test-smoke", level=logging.WARNING)

    def test_smoke_tests_reports_expected_warning_types(self):
        content = "\n".join([
            "## Empty",
            "## Next",
            "tiny",
            "x" * 1300,
            "| A |",
            "| A | B |",
            "<div>",
            r"\frac{1}{2}",
        ])
        page = {"title": "Test", "page_id": 1, "content": content}
        warnings = scraper.run_smoke_tests(page, self.logger, max_line_chars=120)
        joined = "\n".join(warnings)
        self.assertIn("EMPTY_HEADER", joined)
        self.assertIn("SHORT_PROSE_LINE", joined)
        self.assertIn("EXCESSIVE_LINE_LENGTH", joined)
        self.assertIn("BROKEN_MD_TABLE", joined)
        self.assertIn("LEAKED_HTML", joined)
        self.assertIn("LEAKED_LATEX", joined)

    def test_smoke_tests_accepts_clean_content(self):
        content = "### Infobox Summary\n**Type:** Sword\n\nThis is a clean paragraph."
        warnings = scraper.run_smoke_tests(
            {"title": "Sword", "page_id": 2, "content": content},
            self.logger,
        )
        self.assertEqual(warnings, [])

    def test_setup_error_logger_creates_file_and_reuses_logger(self):
        with tempfile.TemporaryDirectory() as tempdir:
            log_path = str(Path(tempdir) / "errors.log")
            logger = scraper.setup_error_logger(log_path)
            same = scraper.setup_error_logger(log_path)
            self.assertIs(logger, same)
            self.assertTrue(Path(log_path).exists())
            for handler in logger.handlers:
                handler.close()
            logger.handlers.clear()


class ApiAndBatchTests(unittest.TestCase):
    def test_api_get_with_backoff_returns_success(self):
        session = Mock()
        response = MockResponse(status_code=200)
        session.get.return_value = response
        self.assertIs(
            scraper._api_get_with_backoff(session, {"action": "query"}),
            response,
        )
        session.get.assert_called_once()

    def test_api_get_with_backoff_retries_and_sleeps(self):
        session = Mock()
        session.get.side_effect = [
            MockResponse(status_code=429, headers={"Retry-After": "3"}),
            MockResponse(status_code=503, headers={}),
            MockResponse(status_code=200),
        ]
        with patch.object(scraper.time, "sleep") as sleep:
            response = scraper._api_get_with_backoff(
                session, {"action": "query"}, max_retries=3, base_backoff=2
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(sleep.call_args_list[0].args[0], 3.0)
        self.assertEqual(sleep.call_args_list[1].args[0], 4.0)

    def test_api_get_with_backoff_returns_non_retryable_error(self):
        session = Mock()
        response = MockResponse(status_code=404)
        session.get.return_value = response
        self.assertIs(
            scraper._api_get_with_backoff(session, {"action": "query"}),
            response,
        )
        session.get.assert_called_once()

    def test_should_ignore_title_patterns(self):
        ignored = (
            "Changelog",
            "Changelog/2026",
            "Gemstone_collection_ui",
            "Test/Alpha",
            "Year 2026",
            "Admin Page",
        )
        for title in ignored:
            with self.subTest(title=title):
                self.assertTrue(scraper.should_ignore_title(title))
        self.assertFalse(scraper.should_ignore_title("Diamond"))

    def test_get_single_page_skips_ignored_title(self):
        self.assertIsNone(scraper.get_single_page("Changelog"))

    def test_get_single_page_fetches_and_parses(self):
        page = raw_page(
            html="<p>This detailed article provides enough substantive content for the parsed page result. It describes the item, its behavior, its uses, and several implementation details for reliable ingestion and retrieval.</p>"
        )
        with patch.object(scraper, "fetch_raw_page", return_value=page):
            result = scraper.get_single_page("Test Page")
        self.assertIsNotNone(result)
        self.assertEqual(result["title"], "Test Page")

    def test_get_single_page_returns_none_on_fetch_failure(self):
        with patch.object(scraper, "fetch_raw_page", return_value=None):
            self.assertIsNone(scraper.get_single_page("Missing"))

    def test_fetch_allpages_titles_filters_ignored_and_stops(self):
        session = Mock()
        session.get.return_value = MockResponse(payload={
            "query": {"allpages": [{"title": "Alpha"}, {"title": "Changelog"}]}
        })
        with patch.object(scraper, "_api_get_with_backoff", return_value=session.get.return_value):
            titles = scraper.fetch_allpages_titles(limit=10, session=session, delay=0)
        self.assertEqual(titles, ["Alpha"])

    def test_fetch_allpages_titles_handles_http_error(self):
        session = Mock()
        response = MockResponse(status_code=500)
        with patch.object(scraper, "_api_get_with_backoff", return_value=response):
            titles = scraper.fetch_allpages_titles(limit=10, session=session, delay=0)
        self.assertEqual(titles, [])

    def test_fetch_allpages_titles_paginates_and_honors_limit(self):
        responses = [
            MockResponse(payload={
                "query": {"allpages": [{"title": "Alpha"}, {"title": "Beta"}]},
                "continue": {"apcontinue": "next"},
            }),
            MockResponse(payload={
                "query": {"allpages": [{"title": "Gamma"}]},
            }),
        ]
        session = Mock()
        with patch.object(scraper, "_api_get_with_backoff", side_effect=responses):
            titles = scraper.fetch_allpages_titles(limit=3, session=session, delay=0)
        self.assertEqual(titles, ["Alpha", "Beta", "Gamma"])

    def test_get_batch_pages_offline_only_uses_cache_and_returns_results(self):
        with tempfile.TemporaryDirectory() as tempdir:
            db_path = str(Path(tempdir) / "cache.db")
            scraper.init_db(db_path)
            scraper.save_raw_page(
                1,
                "Test Page",
                7,
                "<p>This detailed article provides enough substantive content for an offline parsed page. It describes the item, its behavior, its uses, and several implementation details for reliable ingestion and retrieval.</p>",
                db_path,
            )
            with patch.object(scraper, "setup_error_logger", return_value=logging.Logger("batch")):
                results = scraper.get_batch_pages(
                    limit=10,
                    db_path=db_path,
                    delay=0,
                    seed=None,
                    offline_only=True,
                )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Test Page")

    def test_get_batch_pages_online_fetches_parses_and_sleeps(self):
        raw = raw_page(html="<p>This detailed article provides enough substantive content for an online parsed page. It describes the item, its behavior, its uses, and several implementation details for reliable ingestion and retrieval.</p>")
        with patch.object(scraper, "setup_error_logger", return_value=logging.Logger("batch")):
            with patch.object(scraper, "fetch_allpages_titles", return_value=["Test Page"]):
                with patch.object(scraper, "fetch_raw_page", return_value=(raw, False)):
                    with patch.object(scraper.time, "sleep") as sleep:
                        results = scraper.get_batch_pages(limit=1, delay=0.25, seed=None)
        self.assertEqual(len(results), 1)
        sleep.assert_called_once_with(0.25)


if __name__ == "__main__":
    unittest.main()
