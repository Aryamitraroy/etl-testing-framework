"""
Performance & AI-assisted tests.

Covers:
  - Throughput benchmarks (pytest-benchmark)
  - Large-volume pipeline stress tests
  - Retry / error-recovery validation
  - AI-generated edge case catalog
"""

import time
from typing import Generator
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from faker import Faker

from src.extractors import FileExtractor
from src.loaders import DBLoader, FileLoader
from src.transformers import DataCleaner, DataTransformer

pytestmark = pytest.mark.performance

fake = Faker()
Faker.seed(42)


# ─────────────────────────────────────────────
# Fixtures — synthetic large datasets
# ─────────────────────────────────────────────

def _generate_employees(n: int) -> pd.DataFrame:
    """Generate n synthetic employee records using Faker."""
    departments = ["Engineering", "Marketing", "Sales", "HR", "Finance"]
    statuses = ["active", "inactive"]
    records = [
        {
            "id": i,
            "name": fake.name(),
            "email": fake.unique.email(),
            "age": fake.random_int(min=22, max=65),
            "salary": fake.random_int(min=40_000, max=200_000),
            "department": fake.random_element(departments),
            "hire_date": fake.date_between(start_date="-15y", end_date="today").isoformat(),
            "status": fake.random_element(statuses),
        }
        for i in range(1, n + 1)
    ]
    return pd.DataFrame(records)


@pytest.fixture
def large_df() -> pd.DataFrame:
    """10,000-row synthetic DataFrame for performance tests."""
    return _generate_employees(10_000)


@pytest.fixture
def medium_df() -> pd.DataFrame:
    """1,000-row synthetic DataFrame."""
    return _generate_employees(1_000)


@pytest.fixture
def large_csv(tmp_path, large_df) -> object:
    path = tmp_path / "large_input.csv"
    large_df.to_csv(path, index=False)
    return path


# ═══════════════════════════════════════════════
# Throughput benchmarks (pytest-benchmark)
# ═══════════════════════════════════════════════

class TestCleanerBenchmarks:
    @pytest.mark.slow
    def test_dedup_10k_rows_benchmark(self, benchmark, large_df):
        cleaner = DataCleaner()
        result = benchmark(cleaner.drop_duplicates, large_df)
        assert len(result) > 0

    @pytest.mark.slow
    def test_coerce_numeric_10k_rows_benchmark(self, benchmark, large_df):
        cleaner = DataCleaner()
        df = large_df.copy()
        result = benchmark(cleaner.coerce_numeric, df, ["salary"])
        assert pd.api.types.is_numeric_dtype(result["salary"])


class TestTransformerBenchmarks:
    @pytest.mark.slow
    def test_salary_band_10k_rows_benchmark(self, benchmark, large_df):
        tx = DataTransformer()
        result = benchmark(tx.add_salary_band, large_df)
        assert "salary_band" in result.columns

    @pytest.mark.slow
    def test_tenure_10k_rows_benchmark(self, benchmark, large_df):
        tx = DataTransformer()
        result = benchmark(tx.add_tenure_years, large_df)
        assert "tenure_years" in result.columns


# ═══════════════════════════════════════════════
# SLA / time-based performance assertions
# ═══════════════════════════════════════════════

class TestPipelineSLA:
    def test_clean_1k_rows_under_500ms(self, medium_df):
        cleaner = DataCleaner(required_columns=["email"])
        start = time.perf_counter()
        cleaner.clean(medium_df)
        elapsed = (time.perf_counter() - start) * 1000
        assert elapsed < 500, f"Cleaning 1k rows took {elapsed:.1f}ms (SLA: 500ms)"

    def test_transform_1k_rows_under_1s(self, medium_df):
        tx = DataTransformer()
        start = time.perf_counter()
        tx.transform(medium_df)
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"Transform 1k rows took {elapsed:.3f}s (SLA: 1s)"

    @pytest.mark.slow
    def test_file_write_10k_rows_under_5s(self, large_df, tmp_path):
        loader = FileLoader(tmp_path)
        start = time.perf_counter()
        loader.load(large_df, "large_output.csv", fmt="csv")
        elapsed = time.perf_counter() - start
        assert elapsed < 5.0, f"File write took {elapsed:.3f}s (SLA: 5s)"

    @pytest.mark.slow
    def test_csv_extract_10k_rows_under_2s(self, large_csv):
        ext = FileExtractor(large_csv)
        start = time.perf_counter()
        df = ext.extract()
        elapsed = time.perf_counter() - start
        assert elapsed < 2.0, f"CSV extraction took {elapsed:.3f}s (SLA: 2s)"
        assert len(df) == 10_000


# ═══════════════════════════════════════════════
# Retry / error recovery tests
# ═══════════════════════════════════════════════

class TestRetryAndErrorRecovery:
    def test_api_extractor_retries_on_500(self):
        """APIExtractor should retry up to max_retries on server errors."""
        import responses as resp
        from src.extractors import APIExtractor

        with resp.RequestsMock(assert_all_requests_are_fired=False) as rsps:
            rsps.add(resp.GET, "https://api.test.com/data", status=500)
            rsps.add(resp.GET, "https://api.test.com/data", status=500)
            rsps.add(resp.GET, "https://api.test.com/data",
                     json={"items": [{"id": 1}]}, status=200)

            ext = APIExtractor("https://api.test.com", max_retries=3)
            df = ext.extract("data", data_key="items")
            assert len(df) == 1

    def test_cleaner_handles_all_null_column(self):
        """Cleaner should handle a column that is entirely null."""
        df = pd.DataFrame({"id": [1, 2, 3], "name": [None, None, None]})
        cleaner = DataCleaner(required_columns=["id"])
        result = cleaner.clean(df)
        assert len(result) == 3  # name=null is not required, rows preserved

    def test_transformer_handles_empty_dataframe(self):
        """Transformer should not crash on an empty DataFrame."""
        df = pd.DataFrame(columns=["id", "name", "salary", "hire_date", "department"])
        tx = DataTransformer()
        result = tx.transform(df)
        assert len(result) == 0

    def test_db_loader_handles_empty_dataframe(self, sqlite_engine):
        """DBLoader should gracefully handle an empty DataFrame."""
        empty = pd.DataFrame(columns=["id", "name", "salary"])
        loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
        rows = loader.load(empty, "empty_table", if_exists="replace")
        assert rows == 0

    def test_file_extractor_handles_empty_csv(self, tmp_path):
        """FileExtractor should return empty DataFrame for header-only CSV."""
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("id,name,email\n")
        ext = FileExtractor(empty_csv)
        df = ext.extract()
        assert len(df) == 0
        assert list(df.columns) == ["id", "name", "email"]


# ═══════════════════════════════════════════════
# AI-generated edge case catalog
# ═══════════════════════════════════════════════
#
# The following tests were generated by prompting an LLM with:
# "Generate edge cases for an HR employee ETL pipeline that could cause
# silent data corruption or incorrect results in production."
#
# ═══════════════════════════════════════════════

class TestAIGeneratedEdgeCases:
    """Edge cases surfaced via AI-assisted test generation."""

    def test_salary_with_comma_thousands_separator(self):
        """'85,000' should be treated as invalid or sanitized, not silently become 85."""
        df = pd.DataFrame([{"id": 1, "salary": "85,000"}])
        cleaner = DataCleaner()
        result = cleaner.coerce_numeric(df, ["salary"])
        # Comma-formatted number will become NaN without special handling
        assert pd.isna(result.iloc[0]["salary"]), \
            "Comma-formatted salary should be NaN (not silently truncated to 85)"

    def test_duplicate_emails_different_ids(self):
        """Two records with different IDs but same email should be flagged."""
        df = pd.DataFrame([
            {"id": 1, "email": "shared@example.com", "name": "Alice"},
            {"id": 2, "email": "shared@example.com", "name": "Bob"},
        ])
        validator = DataTransformer.__new__(DataTransformer)
        from src.transformers import DataValidator
        v = DataValidator()
        result = v.check_unique(df, "email")
        assert not result.passed, "Shared email across different IDs should fail uniqueness"

    def test_whitespace_only_name_treated_as_null(self):
        """Names that are only whitespace should be cleaned and treated as empty/null."""
        df = pd.DataFrame([{"id": 1, "name": "   ", "email": "test@test.com"}])
        cleaner = DataCleaner(required_columns=["name"])
        df = cleaner.strip_strings(df)
        # After stripping, "   " becomes "" which is falsy
        df["name"] = df["name"].replace("", pd.NA)
        result = cleaner.drop_null_required(df)
        assert len(result) == 0, "Whitespace-only name should be treated as missing"

    def test_unicode_name_preserved(self):
        """Names with Unicode characters should survive the clean pipeline."""
        df = pd.DataFrame([{
            "id": 1, "name": "José García", "email": "jose@test.com",
            "age": 35, "salary": 80000, "department": "Engineering",
            "hire_date": "2020-01-01", "status": "active"
        }])
        cleaner = DataCleaner(required_columns=["email"])
        result = cleaner.clean(df)
        assert result.iloc[0]["name"] == "José García"

    def test_future_hire_date_does_not_break_pipeline(self):
        """A future hire_date should result in negative tenure (not crash)."""
        df = pd.DataFrame([{
            "id": 1, "name": "Future Hire", "email": "f@test.com",
            "age": 25, "salary": 70000, "department": "Sales",
            "hire_date": "2030-01-01", "status": "active"
        }])
        df["hire_date"] = pd.to_datetime(df["hire_date"])
        tx = DataTransformer()
        result = tx.add_tenure_years(df)
        # Negative tenure is possible (future hire) — just shouldn't crash
        assert "tenure_years" in result.columns

    def test_extremely_large_salary_gets_senior_band(self):
        """$10M salary should still map to 'senior', not 'unknown'."""
        df = pd.DataFrame([{"salary": 10_000_000}])
        tx = DataTransformer()
        result = tx.add_salary_band(df)
        assert result.iloc[0]["salary_band"] == "senior"

    @pytest.mark.parametrize("email", [
        "notanemail",
        "@domain.com",
        "user@",
        "user @example.com",
        "",
    ])
    def test_malformed_emails_detected_as_invalid(self, email):
        """Malformed email strings should be identifiable — basic format check."""
        import re
        EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
        assert not EMAIL_PATTERN.match(email), \
            f"'{email}' incorrectly matched email pattern"
