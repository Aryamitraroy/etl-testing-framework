"""Reconciliation Checker — source/target row-count, row-hash, schema-drift,
and outlier checks for catching silent ETL corruption between pipeline stages."""

import hashlib
import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

_DTYPE_CHECKS = {
    int: pd.api.types.is_integer_dtype,
    float: pd.api.types.is_numeric_dtype,
    str: lambda s: s.dtype == object or pd.api.types.is_string_dtype(s),
    bool: pd.api.types.is_bool_dtype,
}


@dataclass
class ReconciliationResult:
    passed: bool
    check: str
    details: str = ""


class ReconciliationChecker:
    """Cross-checks source vs. target data for ETL pipeline integrity."""

    def compare_row_counts(
        self, source_count: int, target_count: int, tolerance_pct: float = 0.0
    ) -> ReconciliationResult:
        """Compare row counts, allowing an optional tolerance (e.g. for expected filtering)."""
        if source_count == 0:
            passed = target_count == 0
            diff_pct = 0.0 if target_count == 0 else 100.0
        else:
            diff_pct = abs(source_count - target_count) / source_count * 100
            passed = diff_pct <= tolerance_pct

        result = ReconciliationResult(
            passed=passed,
            check="row_count_reconciliation",
            details=(
                f"source={source_count}, target={target_count}, "
                f"diff={diff_pct:.2f}% (tolerance={tolerance_pct}%)"
            ),
        )
        if not passed:
            logger.warning(result.details)
        return result

    def row_hash(self, row: pd.Series) -> str:
        """Deterministic SHA-256 hash of a row's values, for content-level diffing."""
        payload = "|".join(str(v) for v in row.values)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def compare_row_hashes(
        self, source_df: pd.DataFrame, target_df: pd.DataFrame, key_column: str
    ) -> ReconciliationResult:
        """Detect rows whose content changed unexpectedly between source and target,
        keyed by `key_column`. Only columns present in both frames are hashed."""
        common_cols = [c for c in source_df.columns if c in target_df.columns and c != key_column]
        src = source_df.set_index(key_column)[common_cols]
        tgt = target_df.set_index(key_column)[common_cols]

        mismatched = [
            key
            for key in src.index.intersection(tgt.index)
            if self.row_hash(src.loc[key]) != self.row_hash(tgt.loc[key])
        ]

        result = ReconciliationResult(
            passed=not mismatched,
            check="row_hash_reconciliation",
            details=f"{len(mismatched)} mismatched rows: {mismatched[:10]}",
        )
        if not result.passed:
            logger.warning(result.details)
        return result

    def detect_schema_drift(
        self, expected_schema: dict[str, type], actual_df: pd.DataFrame
    ) -> ReconciliationResult:
        """Flag columns missing or type-changed vs. an expected schema. Added columns
        are reported but treated as non-breaking (additive schema evolution)."""
        expected_cols = set(expected_schema)
        actual_cols = set(actual_df.columns)
        missing = sorted(expected_cols - actual_cols)
        added = sorted(actual_cols - expected_cols)

        type_mismatches = []
        for col, expected_type in expected_schema.items():
            if col not in actual_df.columns:
                continue
            check = _DTYPE_CHECKS.get(expected_type)
            if check and not check(actual_df[col]):
                type_mismatches.append(
                    f"{col} (expected {expected_type.__name__}, got {actual_df[col].dtype})"
                )

        passed = not missing and not type_mismatches
        result = ReconciliationResult(
            passed=passed,
            check="schema_drift",
            details=f"missing={missing}, added={added}, type_mismatches={type_mismatches}",
        )
        if not passed:
            logger.warning(result.details)
        return result

    def detect_outliers_zscore(
        self, df: pd.DataFrame, column: str, threshold: float = 3.0
    ) -> ReconciliationResult:
        """Flag rows where `column` is more than `threshold` standard deviations from the mean."""
        mean = df[column].mean()
        std = df[column].std()
        if not std or pd.isna(std):
            return ReconciliationResult(
                passed=True, check="outlier_detection", details=f"std=0 for '{column}', skipped"
            )

        z_scores = (df[column] - mean).abs() / std
        outliers = z_scores > threshold
        result = ReconciliationResult(
            passed=not outliers.any(),
            check="outlier_detection",
            details=f"{outliers.sum()} outliers in '{column}' beyond {threshold} std-dev",
        )
        if not result.passed:
            logger.warning(result.details)
        return result