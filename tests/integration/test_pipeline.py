"""
Integration tests — end-to-end ETL pipeline.

Tests the full Extract → Clean → Validate → Transform → Load chain
using only in-memory / tmp_path resources (no external services needed).
"""

import pandas as pd
import pytest

from src.extractors import FileExtractor
from src.loaders import DBLoader, FileLoader
from src.transformers import DataCleaner, DataTransformer, DataValidator

pytestmark = pytest.mark.integration


# ─────────────────────────────────────────────
# Helper: run the full pipeline
# ─────────────────────────────────────────────

def run_pipeline(source_csv, output_dir, sqlite_engine):
    """Full pipeline: CSV → clean → validate → transform → SQLite + CSV."""

    # --- EXTRACT ---
    extractor = FileExtractor(source_csv)
    raw_df = extractor.extract()

    # --- CLEAN ---
    cleaner = DataCleaner(required_columns=["email", "name"])
    df = cleaner.drop_duplicates(raw_df, subset=["id"])
    df = cleaner.drop_null_required(df)
    df = cleaner.coerce_numeric(df, ["salary"])
    df = cleaner.coerce_dates(df, ["hire_date"])
    df = cleaner.filter_valid_age(df, col="age")
    df = df.dropna(subset=["salary"])

    # --- VALIDATE ---
    validator = DataValidator(schema={"id": int, "name": str, "email": str})
    report = validator.validate(df)

    # --- TRANSFORM ---
    tx = DataTransformer()
    df = tx.add_salary_band(df)
    df = tx.normalize_department(df)
    df = tx.add_tenure_years(df)

    # --- LOAD ---
    db_loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
    db_loader.load(df, "employees_processed", if_exists="replace")

    file_loader = FileLoader(output_dir)
    out_path = file_loader.load(df, "employees_processed.csv", fmt="csv")

    return df, report, out_path


# ═══════════════════════════════════════════════
# End-to-end tests
# ═══════════════════════════════════════════════

class TestFullPipeline:
    def test_pipeline_runs_without_error(self, sample_csv, tmp_path, sqlite_engine):
        df, report, out_path = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert df is not None

    def test_pipeline_output_file_created(self, sample_csv, tmp_path, sqlite_engine):
        _, _, out_path = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert out_path.exists()

    def test_pipeline_output_has_rows(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert len(df) > 0

    def test_pipeline_adds_salary_band(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert "salary_band" in df.columns

    def test_pipeline_adds_tenure_years(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert "tenure_years" in df.columns

    def test_pipeline_removes_duplicates(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert df["id"].duplicated().sum() == 0

    def test_pipeline_removes_null_emails(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert df["email"].isna().sum() == 0

    def test_pipeline_removes_invalid_ages(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert (df["age"] >= 0).all()

    def test_pipeline_removes_invalid_salaries(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert pd.api.types.is_numeric_dtype(df["salary"])
        assert df["salary"].isna().sum() == 0

    def test_pipeline_db_row_count_matches_output(self, sample_csv, tmp_path, sqlite_engine):
        df, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        db_df = pd.read_sql_table("employees_processed", con=sqlite_engine)
        assert len(db_df) == len(df)

    def test_pipeline_output_csv_matches_dataframe(self, sample_csv, tmp_path, sqlite_engine):
        df, _, out_path = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        reloaded = pd.read_csv(out_path)
        assert len(reloaded) == len(df)


# ═══════════════════════════════════════════════
# Idempotency tests
# ═══════════════════════════════════════════════

class TestPipelineIdempotency:
    def test_pipeline_idempotent_row_count(self, sample_csv, tmp_path, sqlite_engine):
        """Running pipeline twice should yield same output."""
        df1, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        df2, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert len(df1) == len(df2)

    def test_pipeline_idempotent_columns(self, sample_csv, tmp_path, sqlite_engine):
        df1, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        df2, _, _ = run_pipeline(sample_csv, tmp_path, sqlite_engine)
        assert set(df1.columns) == set(df2.columns)


# ═══════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════

class TestPipelineEdgeCases:
    def test_empty_csv_handled(self, tmp_path, sqlite_engine):
        """Pipeline should handle a CSV with headers but no data rows."""
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("id,name,email,age,salary,department,hire_date,status\n")
        extractor = FileExtractor(empty_csv)
        df = extractor.extract()
        assert len(df) == 0

    def test_all_duplicate_rows(self, tmp_path, sqlite_engine):
        """A file with only duplicate rows should result in 1 unique record."""
        import pandas as pd
        row = {"id": 1, "name": "Test", "email": "t@t.com", "age": 30,
               "salary": 80000, "department": "Engineering",
               "hire_date": "2020-01-01", "status": "active"}
        df = pd.DataFrame([row] * 5)
        csv_path = tmp_path / "dupes.csv"
        df.to_csv(csv_path, index=False)

        ext = FileExtractor(csv_path)
        raw = ext.extract()
        cleaner = DataCleaner()
        cleaned = cleaner.drop_duplicates(raw, subset=["id"])
        assert len(cleaned) == 1
