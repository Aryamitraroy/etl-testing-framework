"""
Unit tests for ETL Loaders.

Covers: FileLoader (CSV, JSON, Parquet), DBLoader (SQLite in-memory).
"""

import pandas as pd
import pytest

from src.loaders import DBLoader, FileLoader

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════
# FileLoader
# ═══════════════════════════════════════════════

class TestFileLoaderCSV:
    def test_load_creates_file(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.csv", fmt="csv")
        assert path.exists()

    def test_load_csv_roundtrip(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.csv", fmt="csv")
        reloaded = pd.read_csv(path)
        assert len(reloaded) == len(clean_df)

    def test_load_raises_if_exists_no_overwrite(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        loader.load(clean_df, "out.csv")
        with pytest.raises(FileExistsError):
            loader.load(clean_df, "out.csv", overwrite=False)


class TestFileLoaderJSON:
    def test_load_json_creates_file(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.json", fmt="json")
        assert path.exists()

    def test_load_json_roundtrip(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.json", fmt="json")
        reloaded = pd.read_json(path, lines=True)
        assert len(reloaded) == len(clean_df)


class TestFileLoaderParquet:
    def test_load_parquet_creates_file(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.parquet", fmt="parquet")
        assert path.exists()

    def test_load_parquet_roundtrip(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        path = loader.load(clean_df, "out.parquet", fmt="parquet")
        reloaded = pd.read_parquet(path)
        assert len(reloaded) == len(clean_df)


class TestFileLoaderPartitioned:
    def test_load_partitioned_creates_multiple_files(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        paths = loader.load_partitioned(clean_df, "department", "employees")
        assert len(paths) == clean_df["department"].nunique()
        for p in paths:
            assert p.exists()

    def test_load_partitioned_data_integrity(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        loader.load_partitioned(clean_df, "department", "employees")
        # Each file should only have rows for its department
        for path in tmp_path.glob("employees_*.csv"):
            part_df = pd.read_csv(path)
            depts = part_df["department"].unique()
            assert len(depts) == 1


class TestFileLoaderUnsupported:
    def test_raises_on_bad_format(self, clean_df, tmp_path):
        loader = FileLoader(tmp_path)
        with pytest.raises(ValueError, match="Unsupported format"):
            loader.load(clean_df, "out.xyz", fmt="xyz")  # type: ignore


# ═══════════════════════════════════════════════
# DBLoader
# ═══════════════════════════════════════════════

class TestDBLoader:
    def test_load_inserts_rows(self, clean_df, sqlite_engine):
        loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
        rows = loader.load(clean_df, "output_table", if_exists="replace")
        assert rows == len(clean_df)

    def test_load_table_readable_after_load(self, clean_df, sqlite_engine):
        loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
        loader.load(clean_df, "output_table", if_exists="replace")
        result = pd.read_sql_table("output_table", con=sqlite_engine)
        assert len(result) == len(clean_df)

    def test_load_append_increases_row_count(self, clean_df, sqlite_engine):
        loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
        loader.load(clean_df, "output_table", if_exists="replace")
        loader.load(clean_df, "output_table", if_exists="append")
        result = pd.read_sql_table("output_table", con=sqlite_engine)
        assert len(result) == 2 * len(clean_df)

    def test_load_replace_resets_table(self, clean_df, sqlite_engine):
        loader = DBLoader("sqlite:///:memory:", engine=sqlite_engine)
        loader.load(clean_df, "output_table", if_exists="replace")
        loader.load(clean_df.head(2), "output_table", if_exists="replace")
        result = pd.read_sql_table("output_table", con=sqlite_engine)
        assert len(result) == 2
