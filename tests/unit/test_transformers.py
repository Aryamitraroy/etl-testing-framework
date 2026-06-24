"""
Unit tests for ETL Transformers.

Covers: DataCleaner, DataValidator, DataTransformer.
"""

import pandas as pd
import pytest

from src.transformers import DataCleaner, DataTransformer, DataValidator

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════
# DataCleaner
# ═══════════════════════════════════════════════

class TestDataCleanerDedup:
    def test_removes_exact_duplicates(self, raw_df):
        cleaner = DataCleaner()
        result = cleaner.drop_duplicates(raw_df)
        assert result["id"].duplicated().sum() == 0

    def test_row_count_decreases_after_dedup(self, raw_df):
        cleaner = DataCleaner()
        result = cleaner.drop_duplicates(raw_df, subset=["id"])
        assert len(result) < len(raw_df)


class TestDataCleanerNullHandling:
    def test_drops_rows_with_null_required_col(self, raw_df):
        cleaner = DataCleaner(required_columns=["email"])
        result = cleaner.drop_null_required(raw_df)
        assert result["email"].isna().sum() == 0

    def test_raises_on_missing_required_column(self, raw_df):
        cleaner = DataCleaner(required_columns=["nonexistent_col"])
        with pytest.raises(ValueError, match="Required columns not found"):
            cleaner.drop_null_required(raw_df)


class TestDataCleanerTypeCoercion:
    def test_coerce_numeric_converts_strings(self, raw_df):
        cleaner = DataCleaner()
        result = cleaner.coerce_numeric(raw_df.copy(), ["salary"])
        assert pd.api.types.is_numeric_dtype(result["salary"])

    def test_coerce_numeric_invalid_becomes_nan(self, raw_df):
        cleaner = DataCleaner()
        result = cleaner.coerce_numeric(raw_df.copy(), ["salary"])
        # "INVALID" row should have NaN
        assert result.loc[raw_df["salary"] == "INVALID", "salary"].isna().all()

    def test_coerce_dates(self, raw_df):
        cleaner = DataCleaner()
        result = cleaner.coerce_dates(raw_df.copy(), ["hire_date"])
        assert pd.api.types.is_datetime64_any_dtype(result["hire_date"])


class TestDataCleanerAgeValidation:
    def test_filter_invalid_age(self, raw_df):
        cleaner = DataCleaner()
        # Eve Davis has age=-5 which is invalid
        result = cleaner.filter_valid_age(raw_df, col="age")
        assert (result["age"] >= 0).all()


class TestDataCleanerFullPipeline:
    def test_clean_pipeline_returns_dataframe(self, raw_df):
        cleaner = DataCleaner(required_columns=["email"])
        result = cleaner.clean(raw_df)
        assert isinstance(result, pd.DataFrame)

    def test_clean_pipeline_reduces_rows(self, raw_df):
        cleaner = DataCleaner(required_columns=["email"])
        result = cleaner.clean(raw_df)
        assert len(result) < len(raw_df)


# ═══════════════════════════════════════════════
# DataValidator
# ═══════════════════════════════════════════════

class TestDataValidatorSchema:
    def test_passes_when_columns_present(self, clean_df):
        validator = DataValidator(schema={"id": int, "name": str})
        report = validator.validate(clean_df)
        assert report.passed

    def test_fails_when_column_missing(self, clean_df):
        validator = DataValidator(schema={"id": int, "nonexistent": str})
        report = validator.validate(clean_df)
        assert not report.passed
        assert any(r.column == "nonexistent" for r in report.failures)


class TestDataValidatorRules:
    def test_check_unique_passes(self, clean_df):
        validator = DataValidator()
        result = validator.check_unique(clean_df, "id")
        assert result.passed

    def test_check_unique_fails_on_dupes(self, raw_df):
        validator = DataValidator()
        result = validator.check_unique(raw_df, "id")
        assert not result.passed
        assert result.failed_rows > 0

    def test_check_not_null_passes(self, clean_df):
        validator = DataValidator()
        result = validator.check_not_null(clean_df, "id")
        assert result.passed

    def test_check_not_null_fails(self, raw_df):
        validator = DataValidator()
        result = validator.check_not_null(raw_df, "email")
        assert not result.passed

    def test_check_range_passes(self, clean_df):
        validator = DataValidator()
        result = validator.check_range(clean_df, "age", 0, 120)
        assert result.passed

    def test_check_referential_integrity(self, clean_df):
        validator = DataValidator()
        allowed = {"Engineering", "Marketing", "Sales", "HR", "Finance"}
        result = validator.check_referential_integrity(clean_df, "department", allowed)
        assert result.passed


class TestValidationReport:
    def test_report_summary_string(self, clean_df):
        validator = DataValidator(schema={"id": int})
        report = validator.validate(clean_df)
        assert "rules passed" in report.summary()


# ═══════════════════════════════════════════════
# DataTransformer
# ═══════════════════════════════════════════════

class TestDataTransformerSalaryBand:
    def test_adds_salary_band_column(self, clean_df):
        tx = DataTransformer()
        result = tx.add_salary_band(clean_df)
        assert "salary_band" in result.columns

    def test_junior_band_assignment(self):
        df = pd.DataFrame([{"salary": 60_000}])
        tx = DataTransformer()
        result = tx.add_salary_band(df)
        assert result.iloc[0]["salary_band"] == "junior"

    def test_mid_band_assignment(self):
        df = pd.DataFrame([{"salary": 85_000}])
        tx = DataTransformer()
        result = tx.add_salary_band(df)
        assert result.iloc[0]["salary_band"] == "mid"

    def test_senior_band_assignment(self):
        df = pd.DataFrame([{"salary": 120_000}])
        tx = DataTransformer()
        result = tx.add_salary_band(df)
        assert result.iloc[0]["salary_band"] == "senior"

    def test_null_salary_returns_none_band(self):
        df = pd.DataFrame([{"salary": None}])
        tx = DataTransformer()
        result = tx.add_salary_band(df)
        assert result.iloc[0]["salary_band"] is None


class TestDataTransformerDepartment:
    def test_normalize_department_title_case(self):
        df = pd.DataFrame([{"department": "  engineering  "}])
        tx = DataTransformer()
        result = tx.normalize_department(df)
        assert result.iloc[0]["department"] == "Engineering"


class TestDataTransformerTenure:
    def test_adds_tenure_years_column(self, clean_df):
        tx = DataTransformer()
        result = tx.add_tenure_years(clean_df)
        assert "tenure_years" in result.columns

    def test_tenure_is_positive(self, clean_df):
        tx = DataTransformer()
        result = tx.add_tenure_years(clean_df)
        assert (result["tenure_years"].dropna() >= 0).all()


class TestDataTransformerColumnOps:
    def test_select_columns(self, clean_df):
        tx = DataTransformer()
        result = tx.select_columns(clean_df, ["id", "name"])
        assert list(result.columns) == ["id", "name"]

    def test_select_columns_raises_on_missing(self, clean_df):
        tx = DataTransformer()
        with pytest.raises(KeyError):
            tx.select_columns(clean_df, ["id", "ghost_col"])

    def test_rename_columns(self, clean_df):
        tx = DataTransformer()
        result = tx.rename_columns(clean_df, {"name": "full_name"})
        assert "full_name" in result.columns
        assert "name" not in result.columns
