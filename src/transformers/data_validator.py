"""Data Validator — schema and business-rule validation."""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    passed: bool
    rule: str
    column: Optional[str] = None
    details: str = ""
    failed_rows: int = 0


@dataclass
class ValidationReport:
    results: list[ValidationResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> list[ValidationResult]:
        return [r for r in self.results if not r.passed]

    def summary(self) -> str:
        total = len(self.results)
        failed = len(self.failures)
        return f"Validation: {total - failed}/{total} rules passed. Failures: {[f.rule for f in self.failures]}"


class DataValidator:
    """Validates DataFrames against schema and business rules."""

    def __init__(self, schema: Optional[dict[str, type]] = None):
        """
        Args:
            schema: dict mapping column name → expected dtype (e.g. {"id": int, "name": str})
        """
        self.schema = schema or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Run all configured validations and return a report."""
        report = ValidationReport()
        report.results.extend(self._check_schema(df))
        report.results.extend(self._check_no_nulls_in_schema_cols(df))
        report.results.append(self._check_not_empty(df))
        if not report.passed:
            for failure in report.failures:
                logger.warning("FAIL [%s] col=%s — %s", failure.rule, failure.column, failure.details)
        return report

    def check_unique(self, df: pd.DataFrame, column: str) -> ValidationResult:
        dupes = df[column].duplicated().sum()
        return ValidationResult(
            passed=dupes == 0,
            rule="unique",
            column=column,
            details=f"{dupes} duplicate values found",
            failed_rows=dupes,
        )

    def check_not_null(self, df: pd.DataFrame, column: str) -> ValidationResult:
        nulls = df[column].isna().sum()
        return ValidationResult(
            passed=nulls == 0,
            rule="not_null",
            column=column,
            details=f"{nulls} null values found",
            failed_rows=nulls,
        )

    def check_range(self, df: pd.DataFrame, column: str, min_val: Any, max_val: Any) -> ValidationResult:
        out_of_range = ((df[column] < min_val) | (df[column] > max_val)).sum()
        return ValidationResult(
            passed=out_of_range == 0,
            rule="range",
            column=column,
            details=f"{out_of_range} values outside [{min_val}, {max_val}]",
            failed_rows=out_of_range,
        )

    def check_referential_integrity(
        self, df: pd.DataFrame, column: str, allowed_values: set
    ) -> ValidationResult:
        invalid = ~df[column].isin(allowed_values)
        count = invalid.sum()
        return ValidationResult(
            passed=count == 0,
            rule="referential_integrity",
            column=column,
            details=f"{count} values not in allowed set",
            failed_rows=count,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_schema(self, df: pd.DataFrame) -> list[ValidationResult]:
        results = []
        for col, expected_type in self.schema.items():
            if col not in df.columns:
                results.append(
                    ValidationResult(
                        passed=False,
                        rule="schema_column_exists",
                        column=col,
                        details=f"Column '{col}' missing from DataFrame",
                    )
                )
        return results

    def _check_no_nulls_in_schema_cols(self, df: pd.DataFrame) -> list[ValidationResult]:
        results = []
        for col in self.schema:
            if col in df.columns:
                results.append(self.check_not_null(df, col))
        return results

    def _check_not_empty(self, df: pd.DataFrame) -> ValidationResult:
        return ValidationResult(
            passed=len(df) > 0,
            rule="not_empty",
            details=f"DataFrame has {len(df)} rows",
        )
