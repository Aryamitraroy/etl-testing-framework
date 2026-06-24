"""
Golden-file regression test — the classic snapshot pattern for catching
unintended changes to transformation logic.

Runs Extract -> Clean -> add_salary_band against the checked-in
`data/sample_input.csv` and diffs the result against `data/expected_output.csv`.

`tenure_years` is intentionally excluded from this pipeline (and the golden
file) because it's computed relative to "today" — including it would make
the snapshot flaky across days.
"""

import pandas as pd
import pytest

from src.extractors import FileExtractor
from src.transformers import DataCleaner, DataTransformer

pytestmark = pytest.mark.e2e


def run_golden_pipeline(input_csv) -> pd.DataFrame:
    """Extract -> Clean -> add_salary_band, matching data/expected_output.csv."""
    df = FileExtractor(input_csv).extract()

    cleaner = DataCleaner(required_columns=["email", "name", "hire_date"])
    df = cleaner.drop_duplicates(df, subset=["id"])
    df = cleaner.drop_null_required(df)
    df = cleaner.coerce_numeric(df, ["salary"])
    df = df.dropna(subset=["salary"])
    df = cleaner.filter_valid_age(df, col="age")
    df = cleaner.coerce_dates(df, ["hire_date"])

    tx = DataTransformer()
    df = tx.add_salary_band(df)

    return df.sort_values("id").reset_index(drop=True)


@pytest.fixture
def golden_input_path(data_dir):
    return data_dir / "sample_input.csv"


@pytest.fixture
def golden_expected(data_dir):
    expected = pd.read_csv(data_dir / "expected_output.csv")
    expected["hire_date"] = pd.to_datetime(expected["hire_date"])
    return expected.sort_values("id").reset_index(drop=True)


class TestGoldenFilePipeline:
    def test_output_matches_golden_file_exactly(self, golden_input_path, golden_expected):
        actual = run_golden_pipeline(golden_input_path)
        pd.testing.assert_frame_equal(actual, golden_expected, check_dtype=False)

    def test_output_row_count_matches_golden(self, golden_input_path, golden_expected):
        actual = run_golden_pipeline(golden_input_path)
        assert len(actual) == len(golden_expected)

    def test_output_columns_match_golden(self, golden_input_path, golden_expected):
        actual = run_golden_pipeline(golden_input_path)
        assert list(actual.columns) == list(golden_expected.columns)

    def test_dropped_rows_match_expected_exclusions(self, golden_input_path):
        """Confirm *why* rows were dropped, not just that the final count matches."""
        raw = FileExtractor(golden_input_path).extract()
        actual = run_golden_pipeline(golden_input_path)
        dropped_ids = set(raw["id"]) - set(actual["id"])
        # id=3 null email, id=5 invalid age, id=6 invalid salary, id=8 missing hire_date.
        # The duplicate id=1 row collapses into the surviving id=1, so it isn't "dropped".
        assert dropped_ids == {3, 5, 6, 8}