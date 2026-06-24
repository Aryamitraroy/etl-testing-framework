"""
Unit tests for ReconciliationChecker.

Covers: row-count reconciliation, row-hash diffing, schema-drift detection,
and z-score outlier detection.
"""

import pandas as pd
import pytest

from src.transformers import ReconciliationChecker

pytestmark = pytest.mark.unit


@pytest.fixture
def checker() -> ReconciliationChecker:
    return ReconciliationChecker()


# ═══════════════════════════════════════════════
# Row-count reconciliation
# ═══════════════════════════════════════════════

class TestRowCountReconciliation:
    def test_exact_match_passes(self, checker):
        result = checker.compare_row_counts(100, 100)
        assert result.passed

    def test_mismatch_without_tolerance_fails(self, checker):
        result = checker.compare_row_counts(100, 90)
        assert not result.passed

    def test_mismatch_within_tolerance_passes(self, checker):
        result = checker.compare_row_counts(100, 95, tolerance_pct=10)
        assert result.passed

    def test_mismatch_beyond_tolerance_fails(self, checker):
        result = checker.compare_row_counts(100, 80, tolerance_pct=10)
        assert not result.passed

    def test_both_zero_passes(self, checker):
        result = checker.compare_row_counts(0, 0)
        assert result.passed

    def test_source_zero_target_nonzero_fails(self, checker):
        result = checker.compare_row_counts(0, 5)
        assert not result.passed


# ═══════════════════════════════════════════════
# Row-hash reconciliation
# ═══════════════════════════════════════════════

class TestRowHashReconciliation:
    def test_identical_frames_pass(self, checker):
        df = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
        result = checker.compare_row_hashes(df, df.copy(), key_column="id")
        assert result.passed

    def test_changed_value_detected(self, checker):
        source = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
        target = pd.DataFrame({"id": [1, 2], "value": [10, 999]})
        result = checker.compare_row_hashes(source, target, key_column="id")
        assert not result.passed
        assert "2" in result.details

    def test_extra_columns_in_target_ignored(self, checker):
        """Columns only present in one frame shouldn't trigger a false mismatch."""
        source = pd.DataFrame({"id": [1], "value": [10]})
        target = pd.DataFrame({"id": [1], "value": [10], "extra_col": ["new"]})
        result = checker.compare_row_hashes(source, target, key_column="id")
        assert result.passed

    def test_disjoint_keys_pass_trivially(self, checker):
        """Rows with no matching key on the other side aren't compared, so nothing fails."""
        source = pd.DataFrame({"id": [1], "value": [10]})
        target = pd.DataFrame({"id": [2], "value": [20]})
        result = checker.compare_row_hashes(source, target, key_column="id")
        assert result.passed


# ═══════════════════════════════════════════════
# Schema drift detection
# ═══════════════════════════════════════════════

class TestSchemaDriftDetection:
    def test_matching_schema_passes(self, checker):
        df = pd.DataFrame({"id": [1, 2], "name": ["a", "b"], "salary": [1.0, 2.0]})
        result = checker.detect_schema_drift({"id": int, "name": str, "salary": float}, df)
        assert result.passed

    def test_missing_column_fails(self, checker):
        df = pd.DataFrame({"id": [1, 2]})
        result = checker.detect_schema_drift({"id": int, "name": str}, df)
        assert not result.passed
        assert "name" in result.details

    def test_type_mismatch_fails(self, checker):
        df = pd.DataFrame({"id": ["not", "an", "int"]})
        result = checker.detect_schema_drift({"id": int}, df)
        assert not result.passed

    def test_added_column_does_not_fail(self, checker):
        """Additive schema evolution (new column) is reported but non-breaking."""
        df = pd.DataFrame({"id": [1, 2], "new_field": ["x", "y"]})
        result = checker.detect_schema_drift({"id": int}, df)
        assert result.passed
        assert "new_field" in result.details


# ═══════════════════════════════════════════════
# Outlier detection
# ═══════════════════════════════════════════════

class TestOutlierDetection:
    def test_no_outliers_passes(self, checker):
        df = pd.DataFrame({"salary": [50_000, 52_000, 51_000, 49_000, 50_500]})
        result = checker.detect_outliers_zscore(df, "salary", threshold=3.0)
        assert result.passed

    def test_extreme_outlier_detected(self, checker):
        # A single huge outlier among too few points inflates std enough to mask
        # its own z-score (the classic limitation of z-score detection on small N) —
        # use a wider sample so the outlier's z-score actually clears the threshold.
        df = pd.DataFrame({"salary": [50_000] * 19 + [1_000_000]})
        result = checker.detect_outliers_zscore(df, "salary", threshold=3.0)
        assert not result.passed

    def test_zero_std_skips_gracefully(self, checker):
        """A constant column has std=0 — should not divide by zero or false-positive."""
        df = pd.DataFrame({"salary": [50_000, 50_000, 50_000]})
        result = checker.detect_outliers_zscore(df, "salary")
        assert result.passed