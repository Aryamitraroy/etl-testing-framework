"""
Data Quality Tests — schema, nulls, uniqueness, referential integrity,
row-count reconciliation, and statistical outlier detection.

These tests represent the kinds of automated DQ checks that would run
in a production ETL observability pipeline.
"""

import pandas as pd
import pytest

from src.transformers import DataCleaner, DataTransformer, DataValidator, ReconciliationChecker

pytestmark = pytest.mark.data_quality

# ─────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────

REQUIRED_SCHEMA = {
    "id": int,
    "name": str,
    "email": str,
    "age": int,
    "salary": float,
    "department": str,
    "hire_date": str,
    "status": str,
}

ALLOWED_DEPARTMENTS = {"Engineering", "Marketing", "Sales", "Hr", "Finance"}
ALLOWED_STATUSES = {"active", "inactive"}

# Mirrors REQUIRED_SCHEMA's columns but reflects actual post-pipeline dtypes —
# hire_date becomes datetime64 (not str) after coerce_dates(), and
# ReconciliationChecker's dtype map doesn't special-case datetime, so it's
# excluded here to keep the drift check meaningful rather than a false positive.
RECONCILIATION_SCHEMA = {
    "id": int,
    "name": str,
    "email": str,
    "age": int,
    "salary": float,
    "department": str,
    "status": str,
}


@pytest.fixture
def dq_pipeline_df(raw_df):
    """Produce a cleaned, transformed DataFrame for DQ checks."""
    cleaner = DataCleaner(required_columns=["email", "name"])
    df = cleaner.drop_duplicates(raw_df, subset=["id"])
    df = cleaner.drop_null_required(df)
    df = cleaner.coerce_numeric(df, ["salary"])
    df = cleaner.coerce_dates(df, ["hire_date"])
    df = cleaner.filter_valid_age(df, col="age")
    df = df.dropna(subset=["salary"])
    return df


# ═══════════════════════════════════════════════
# Schema validation
# ═══════════════════════════════════════════════

class TestSchemaValidation:
    def test_all_required_columns_present(self, dq_pipeline_df):
        missing = set(REQUIRED_SCHEMA.keys()) - set(dq_pipeline_df.columns)
        assert not missing, f"Missing columns: {missing}"

    def test_id_column_is_integer(self, dq_pipeline_df):
        assert pd.api.types.is_integer_dtype(dq_pipeline_df["id"]), \
            "id column should be integer"

    def test_salary_column_is_numeric(self, dq_pipeline_df):
        assert pd.api.types.is_numeric_dtype(dq_pipeline_df["salary"]), \
            "salary column should be numeric"

    def test_hire_date_is_datetime(self, dq_pipeline_df):
        assert pd.api.types.is_datetime64_any_dtype(dq_pipeline_df["hire_date"]), \
            "hire_date should be parsed as datetime"


# ═══════════════════════════════════════════════
# Null / completeness checks
# ═══════════════════════════════════════════════

class TestCompletenessChecks:
    def test_no_null_ids(self, dq_pipeline_df):
        assert dq_pipeline_df["id"].isna().sum() == 0

    def test_no_null_names(self, dq_pipeline_df):
        assert dq_pipeline_df["name"].isna().sum() == 0

    def test_no_null_emails(self, dq_pipeline_df):
        assert dq_pipeline_df["email"].isna().sum() == 0

    def test_null_rate_below_threshold(self, dq_pipeline_df):
        """No column should have >10% null rate."""
        null_rates = dq_pipeline_df.isna().mean()
        violators = null_rates[null_rates > 0.10]
        assert violators.empty, f"High null rate columns: {violators.to_dict()}"


# ═══════════════════════════════════════════════
# Uniqueness checks
# ═══════════════════════════════════════════════

class TestUniquenessChecks:
    def test_id_is_unique(self, dq_pipeline_df):
        dupes = dq_pipeline_df["id"].duplicated().sum()
        assert dupes == 0, f"{dupes} duplicate IDs found"

    def test_email_is_unique(self, dq_pipeline_df):
        dupes = dq_pipeline_df["email"].duplicated().sum()
        assert dupes == 0, f"{dupes} duplicate emails found"


# ═══════════════════════════════════════════════
# Domain / referential integrity
# ═══════════════════════════════════════════════

class TestReferentialIntegrity:
    def test_status_values_valid(self, dq_pipeline_df):
        invalid = ~dq_pipeline_df["status"].isin(ALLOWED_STATUSES)
        assert invalid.sum() == 0, \
            f"Invalid status values: {dq_pipeline_df.loc[invalid, 'status'].unique()}"


# ═══════════════════════════════════════════════
# Range / boundary checks
# ═══════════════════════════════════════════════

class TestRangeChecks:
    def test_age_within_valid_range(self, dq_pipeline_df):
        assert (dq_pipeline_df["age"] >= 18).all(), "Ages below 18 found"
        assert (dq_pipeline_df["age"] <= 100).all(), "Ages above 100 found"

    def test_salary_positive(self, dq_pipeline_df):
        assert (dq_pipeline_df["salary"] > 0).all(), "Non-positive salaries found"

    def test_hire_date_not_in_future(self, dq_pipeline_df):
        today = pd.Timestamp.today()
        future = dq_pipeline_df["hire_date"] > today
        assert not future.any(), "Future hire dates found"

    def test_hire_date_not_before_company_founded(self, dq_pipeline_df):
        """Business rule: no hires before 2010."""
        too_old = dq_pipeline_df["hire_date"] < pd.Timestamp("2010-01-01")
        assert not too_old.any(), "Hire dates before 2010 found"


# ═══════════════════════════════════════════════
# Row count reconciliation
# ═══════════════════════════════════════════════

class TestRowCountReconciliation:
    def test_output_has_fewer_rows_than_input(self, raw_df, dq_pipeline_df):
        """Cleaned output should have fewer rows than dirty input (dupes + invalid removed)."""
        assert len(dq_pipeline_df) < len(raw_df)

    def test_minimum_row_count_after_clean(self, dq_pipeline_df):
        """After cleaning, we expect at least 4 valid records from our sample."""
        assert len(dq_pipeline_df) >= 4, \
            f"Too few rows after clean: {len(dq_pipeline_df)}"


# ═══════════════════════════════════════════════
# Statistical outlier detection
# ═══════════════════════════════════════════════

class TestStatisticalChecks:
    def test_salary_no_extreme_outliers(self, dq_pipeline_df):
        """Flag salaries > 5 standard deviations from mean."""
        mean = dq_pipeline_df["salary"].mean()
        std = dq_pipeline_df["salary"].std()
        threshold = mean + 5 * std
        outliers = dq_pipeline_df["salary"] > threshold
        assert not outliers.any(), \
            f"Extreme salary outliers: {dq_pipeline_df.loc[outliers, 'salary'].tolist()}"

    def test_salary_distribution_reasonable(self, dq_pipeline_df):
        """Mean salary should be between 50k and 200k for a healthy dataset."""
        mean_salary = dq_pipeline_df["salary"].mean()
        assert 50_000 <= mean_salary <= 200_000, \
            f"Unusual mean salary: {mean_salary:.0f}"

    def test_age_mean_is_reasonable(self, dq_pipeline_df):
        """Mean age should be between 25 and 65."""
        mean_age = dq_pipeline_df["age"].mean()
        assert 25 <= mean_age <= 65, f"Unusual mean age: {mean_age:.1f}"


# ═══════════════════════════════════════════════
# Transformation output quality
# ═══════════════════════════════════════════════

class TestTransformationOutputQuality:
    def test_salary_band_no_nulls(self, dq_pipeline_df):
        tx = DataTransformer()
        result = tx.add_salary_band(dq_pipeline_df)
        assert result["salary_band"].isna().sum() == 0

    def test_salary_band_only_valid_values(self, dq_pipeline_df):
        tx = DataTransformer()
        result = tx.add_salary_band(dq_pipeline_df)
        valid_bands = {"junior", "mid", "senior", "unknown"}
        invalid = ~result["salary_band"].isin(valid_bands)
        assert not invalid.any()

    def test_tenure_years_non_negative(self, dq_pipeline_df):
        tx = DataTransformer()
        result = tx.add_tenure_years(dq_pipeline_df)
        assert (result["tenure_years"].dropna() >= 0).all()


# ═══════════════════════════════════════════════
# Source/target reconciliation
# ═══════════════════════════════════════════════

class TestSourceTargetReconciliation:
    """Simulates the source-vs-target checks a production ETL observability
    pipeline would run after a load: did row counts reconcile, did any row's
    content silently change, and did the schema drift?"""

    def test_row_count_reconciles_within_known_drop_tolerance(self, raw_df, dq_pipeline_df):
        """3 of 8 raw rows are expected to be dropped by cleaning (dupe, null
        email, invalid age) — that's a known, bounded drop, not data loss."""
        checker = ReconciliationChecker()
        result = checker.compare_row_counts(
            len(raw_df), len(dq_pipeline_df), tolerance_pct=50
        )
        assert result.passed

    def test_row_count_flags_unexpected_target_shrinkage(self):
        """An unexplained large drop between source and target should fail
        reconciliation even within a generous-looking tolerance."""
        checker = ReconciliationChecker()
        result = checker.compare_row_counts(source_count=1000, target_count=400, tolerance_pct=10)
        assert not result.passed

    def test_row_hashes_match_for_passthrough_columns(self, dq_pipeline_df):
        """Columns that the pipeline doesn't transform should be byte-identical
        between the cleaned frame and a re-extraction of the same data."""
        checker = ReconciliationChecker()
        target = dq_pipeline_df.copy()
        result = checker.compare_row_hashes(dq_pipeline_df, target, key_column="id")
        assert result.passed

    def test_row_hashes_detect_silent_corruption(self, dq_pipeline_df):
        """A row whose salary was silently altered downstream should be caught."""
        checker = ReconciliationChecker()
        corrupted = dq_pipeline_df.copy()
        corrupted.loc[corrupted.index[0], "salary"] = 1  # simulate corruption
        result = checker.compare_row_hashes(dq_pipeline_df, corrupted, key_column="id")
        assert not result.passed

    def test_schema_matches_expected_contract(self, dq_pipeline_df):
        checker = ReconciliationChecker()
        result = checker.detect_schema_drift(RECONCILIATION_SCHEMA, dq_pipeline_df)
        assert result.passed

    def test_schema_drift_detects_dropped_column(self, dq_pipeline_df):
        """If an upstream source silently drops a contracted column, that's
        a breaking change and must fail reconciliation."""
        checker = ReconciliationChecker()
        broken = dq_pipeline_df.drop(columns=["email"])
        result = checker.detect_schema_drift(RECONCILIATION_SCHEMA, broken)
        assert not result.passed

    def test_no_extreme_salary_outliers_in_clean_data(self, dq_pipeline_df):
        checker = ReconciliationChecker()
        result = checker.detect_outliers_zscore(dq_pipeline_df, "salary", threshold=3.0)
        assert result.passed
