"""
conftest.py — Shared fixtures for the ETL test suite.

Fixtures are organized into:
  - Raw DataFrames (dirty data)
  - Cleaned DataFrames (post-cleaner)
  - File paths (CSV / JSON)
  - In-memory SQLite engine (DB tests)
  - Mocked HTTP responses (API tests)
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine

# ─────────────────────────────────────────────
# Raw / dirty sample data
# ─────────────────────────────────────────────

RAW_RECORDS = [
    {"id": 1, "name": "Alice Johnson", "email": "alice@example.com", "age": 32, "salary": 85000, "department": "Engineering", "hire_date": "2021-03-15", "status": "active"},
    {"id": 2, "name": "Bob Smith",     "email": "bob@example.com",   "age": 45, "salary": 92000, "department": "Marketing",   "hire_date": "2019-07-22", "status": "active"},
    {"id": 3, "name": "Carol White",   "email": None,                "age": 28, "salary": 67000, "department": "Sales",       "hire_date": "2022-01-10", "status": "active"},   # null email
    {"id": 4, "name": "Dave Brown",    "email": "dave@example.com",  "age": 51, "salary": 115000,"department": "Engineering", "hire_date": "2017-11-05", "status": "inactive"},
    {"id": 5, "name": "Eve Davis",     "email": "eve@example.com",   "age": -5, "salary": 78000, "department": "HR",          "hire_date": "2023-06-30", "status": "active"},   # invalid age
    {"id": 6, "name": "Frank Miller",  "email": "frank@example.com", "age": 39, "salary": "INVALID", "department": "Finance","hire_date": "2020-09-14", "status": "active"},   # bad salary
    {"id": 7, "name": "Grace Wilson",  "email": "grace@example.com", "age": 44, "salary": 95000, "department": "Engineering", "hire_date": "2018-04-28", "status": "active"},
    # duplicate of id=1
    {"id": 1, "name": "Alice Johnson", "email": "alice@example.com", "age": 32, "salary": 85000, "department": "Engineering", "hire_date": "2021-03-15", "status": "active"},
]


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Raw, dirty DataFrame with nulls, bad types, dupes, and invalid values."""
    return pd.DataFrame(RAW_RECORDS)


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Minimal clean DataFrame (valid rows only, numeric salary)."""
    records = [r for r in RAW_RECORDS if r["email"] and r["age"] > 0 and str(r["salary"]).isdigit()]
    df = pd.DataFrame(records).drop_duplicates(subset=["id"])
    df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
    return df.reset_index(drop=True)


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Path to the repo-level `data/` directory (sample fixtures + golden files)."""
    return Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def sample_csv(tmp_path) -> Path:
    """Write raw_df to a temp CSV and return the path."""
    path = tmp_path / "input.csv"
    pd.DataFrame(RAW_RECORDS).to_csv(path, index=False)
    return path


@pytest.fixture
def sample_json(tmp_path) -> Path:
    """Write raw records to a temp JSON file and return the path."""
    path = tmp_path / "input.json"
    path.write_text(json.dumps(RAW_RECORDS), encoding="utf-8")
    return path


@pytest.fixture
def sample_jsonl(tmp_path) -> Path:
    """Write raw records to a temp JSONL file and return the path."""
    path = tmp_path / "input.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in RAW_RECORDS), encoding="utf-8")
    return path


# ─────────────────────────────────────────────
# In-memory SQLite engine
# ─────────────────────────────────────────────

@pytest.fixture
def sqlite_engine():
    """Ephemeral in-memory SQLite engine — torn down after each test."""
    engine = create_engine("sqlite:///:memory:")
    yield engine
    engine.dispose()


@pytest.fixture
def sqlite_engine_with_data(sqlite_engine, clean_df):
    """SQLite engine pre-loaded with the clean DataFrame in 'employees' table."""
    clean_df.to_sql("employees", con=sqlite_engine, if_exists="replace", index=False)
    yield sqlite_engine


# ─────────────────────────────────────────────
# API mock helpers (used with `responses` library)
# ─────────────────────────────────────────────

API_BASE_URL = "https://api.test-company.com"

MOCK_API_RESPONSE = {
    "data": [
        {"id": 101, "product": "Widget A", "price": 9.99,  "stock": 150},
        {"id": 102, "product": "Widget B", "price": 19.99, "stock": 80},
        {"id": 103, "product": "Widget C", "price": 4.99,  "stock": 300},
    ]
}


@pytest.fixture
def api_base_url() -> str:
    return API_BASE_URL


@pytest.fixture
def mock_api_response() -> dict:
    return MOCK_API_RESPONSE
