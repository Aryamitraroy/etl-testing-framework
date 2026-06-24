"""Data Cleaner — standardizes and sanitizes raw DataFrames."""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """Handles deduplication, null removal, and type coercion."""

    def __init__(self, required_columns: Optional[list[str]] = None):
        self.required_columns = required_columns or []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run full cleaning pipeline and return cleaned DataFrame."""
        logger.info("Starting clean: %d rows", len(df))
        df = self.drop_duplicates(df)
        df = self.drop_null_required(df)
        df = self.strip_strings(df)
        logger.info("After clean: %d rows", len(df))
        return df

    def drop_duplicates(self, df: pd.DataFrame, subset: Optional[list[str]] = None) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates(subset=subset)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d duplicate rows", dropped)
        return df.reset_index(drop=True)

    def drop_null_required(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows where any required column is null."""
        if not self.required_columns:
            return df
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Required columns not found: {missing}")
        before = len(df)
        df = df.dropna(subset=self.required_columns)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with null required fields", dropped)
        return df.reset_index(drop=True)

    def strip_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip leading/trailing whitespace from all string columns."""
        str_cols = df.select_dtypes(include="object").columns
        df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())
        return df

    def coerce_numeric(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Coerce columns to numeric; invalid values become NaN."""
        for col in columns:
            original_non_null = df[col].notna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            coerced = original_non_null - df[col].notna().sum()
            if coerced:

                logger.warning("Coerced %d non-numeric values in '%s' to NaN", coerced, col)
        return df

    def coerce_dates(self, df: pd.DataFrame, columns: list[str], fmt: Optional[str] = None) -> pd.DataFrame:
        """Parse date columns; invalid values become NaT."""
        for col in columns:
            df[col] = pd.to_datetime(df[col], format=fmt, errors="coerce")
        return df

    def filter_valid_age(self, df: pd.DataFrame, col: str = "age", min_age: int = 0, max_age: int = 120) -> pd.DataFrame:
        """Remove rows where age is outside [min_age, max_age]."""
        before = len(df)
        df = df[(df[col] >= min_age) & (df[col] <= max_age)]
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with invalid age", dropped)
        return df.reset_index(drop=True)
