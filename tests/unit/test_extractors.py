"""
Unit tests for ETL Extractors.

Covers: FileExtractor (CSV, JSON, JSONL), APIExtractor (with HTTP mocks),
        DBExtractor (in-memory SQLite).
"""

import json

import pandas as pd
import pytest
import responses as responses_lib

from src.extractors import APIExtractor, DBExtractor, FileExtractor

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════
# FileExtractor
# ═══════════════════════════════════════════════

class TestFileExtractorCSV:
    def test_extract_returns_dataframe(self, sample_csv):
        ext = FileExtractor(sample_csv)
        df = ext.extract()
        assert isinstance(df, pd.DataFrame)

    def test_extract_correct_row_count(self, sample_csv):
        ext = FileExtractor(sample_csv)
        df = ext.extract()
        assert len(df) == 8  # RAW_RECORDS has 8 rows (including duplicate)

    def test_extract_expected_columns(self, sample_csv):
        ext = FileExtractor(sample_csv)
        df = ext.extract()
        expected = {"id", "name", "email", "age", "salary", "department", "hire_date", "status"}
        assert expected.issubset(set(df.columns))

    def test_get_row_count_matches_extract(self, sample_csv):
        ext = FileExtractor(sample_csv)
        assert ext.get_row_count() == len(ext.extract())


class TestFileExtractorJSON:
    def test_extract_json_returns_dataframe(self, sample_json):
        ext = FileExtractor(sample_json)
        df = ext.extract()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 8


class TestFileExtractorJSONL:
    def test_extract_jsonl_returns_dataframe(self, sample_jsonl):
        ext = FileExtractor(sample_jsonl)
        df = ext.extract()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 8


class TestFileExtractorErrors:
    def test_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            FileExtractor(tmp_path / "missing.csv")

    def test_raises_unsupported_format(self, tmp_path):
        bad_file = tmp_path / "data.xlsx"
        bad_file.write_bytes(b"fake")
        with pytest.raises(ValueError, match="Unsupported format"):
            FileExtractor(bad_file)


# ═══════════════════════════════════════════════
# APIExtractor
# ═══════════════════════════════════════════════

class TestAPIExtractor:
    @responses_lib.activate
    def test_extract_returns_dataframe(self, api_base_url, mock_api_response):
        responses_lib.add(
            responses_lib.GET,
            f"{api_base_url}/products",
            json=mock_api_response,
            status=200,
        )
        ext = APIExtractor(api_base_url)
        df = ext.extract("products", data_key="data")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    @responses_lib.activate
    def test_extract_correct_columns(self, api_base_url, mock_api_response):
        responses_lib.add(
            responses_lib.GET,
            f"{api_base_url}/products",
            json=mock_api_response,
            status=200,
        )
        ext = APIExtractor(api_base_url)
        df = ext.extract("products", data_key="data")
        assert set(df.columns) == {"id", "product", "price", "stock"}

    @responses_lib.activate
    def test_raises_on_http_error(self, api_base_url):
        responses_lib.add(
            responses_lib.GET,
            f"{api_base_url}/broken",
            status=500,
        )
        ext = APIExtractor(api_base_url, max_retries=1)
        with pytest.raises(Exception):  # HTTPError after retries exhausted
            ext.extract("broken")

    @responses_lib.activate
    def test_health_check_true_on_200(self, api_base_url):
        responses_lib.add(responses_lib.GET, api_base_url, status=200)
        ext = APIExtractor(api_base_url)
        assert ext.health_check() is True

    @responses_lib.activate
    def test_health_check_false_on_500(self, api_base_url):
        responses_lib.add(responses_lib.GET, api_base_url, status=500)
        ext = APIExtractor(api_base_url)
        assert ext.health_check() is False


# ═══════════════════════════════════════════════
# DBExtractor
# ═══════════════════════════════════════════════

class TestDBExtractor:
    def test_extract_query(self, sqlite_engine_with_data):
        ext = DBExtractor("sqlite:///:memory:", engine=sqlite_engine_with_data)
        df = ext.extract_query("SELECT * FROM employees")
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_extract_query_filters(self, sqlite_engine_with_data):
        ext = DBExtractor("sqlite:///:memory:", engine=sqlite_engine_with_data)
        df = ext.extract_query("SELECT * FROM employees WHERE department = 'Engineering'")
        assert all(df["department"] == "Engineering")

    def test_table_exists_true(self, sqlite_engine_with_data):
        ext = DBExtractor("sqlite:///:memory:", engine=sqlite_engine_with_data)
        assert ext.table_exists("employees") is True

    def test_table_exists_false(self, sqlite_engine_with_data):
        ext = DBExtractor("sqlite:///:memory:", engine=sqlite_engine_with_data)
        assert ext.table_exists("nonexistent_table") is False

    def test_get_table_count(self, sqlite_engine_with_data):
        ext = DBExtractor("sqlite:///:memory:", engine=sqlite_engine_with_data)
        count = ext.get_table_count("employees")
        assert count > 0
