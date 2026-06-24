"""Data Transformer — business-logic enrichment and reshaping."""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataTransformer:
    """Applies business-logic transformations to a cleaned DataFrame."""

    SALARY_BANDS = {
        "junior":  (0,      75_000),
        "mid":     (75_001, 100_000),
        "senior":  (100_001, float("inf")),
    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full transformation pipeline."""
        logger.info("Starting transform: %d rows", len(df))
        df = self.add_salary_band(df)
        df = self.normalize_department(df)
        df = self.add_tenure_years(df)
        logger.info("Transform complete: %d rows", len(df))
        return df

    def add_salary_band(self, df: pd.DataFrame, salary_col: str = "salary") -> pd.DataFrame:
        """Classify salary into junior / mid / senior bands."""
        def _band(salary):
            if pd.isna(salary):
                return None
            for band, (lo, hi) in self.SALARY_BANDS.items():
                if lo <= salary <= hi:
                    return band
            return "unknown"

        df = df.copy()
        df["salary_band"] = df[salary_col].apply(_band)
        logger.info("Added salary_band column")
        return df

    def normalize_department(self, df: pd.DataFrame, dept_col: str = "department") -> pd.DataFrame:
        """Standardize department name casing."""
        df = df.copy()
        if dept_col in df.columns:
            df[dept_col] = df[dept_col].str.title().str.strip()
        return df

    def add_tenure_years(
        self,
        df: pd.DataFrame,
        hire_col: str = "hire_date",
        reference_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """Compute years of tenure from hire_date to reference_date (defaults to today)."""
        df = df.copy()
        if hire_col not in df.columns:
            return df
        ref = reference_date or pd.Timestamp.today().normalize()
        df[hire_col] = pd.to_datetime(df[hire_col], errors="coerce")
        df["tenure_years"] = ((ref - df[hire_col]).dt.days / 365.25).round(1)
        return df

    def select_columns(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Return DataFrame with only the specified columns (in order)."""
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        return df[columns].copy()

    def rename_columns(self, df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
        """Rename columns per mapping dict."""
        return df.rename(columns=mapping)
