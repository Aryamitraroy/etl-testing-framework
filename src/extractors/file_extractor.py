"""File Extractor — reads CSV, JSON, and JSONL sources into DataFrames."""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FileExtractor:
    """Extracts data from flat files (CSV / JSON / JSONL)."""

    SUPPORTED_FORMATS = {".csv", ".json", ".jsonl"}

    def __init__(self, source_path: str | Path, encoding: str = "utf-8"):
        self.source_path = Path(source_path)
        self.encoding = encoding
        self._validate_source()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, **kwargs) -> pd.DataFrame:
        """Extract data and return a DataFrame."""
        suffix = self.source_path.suffix.lower()
        logger.info("Extracting from %s (%s)", self.source_path, suffix)

        if suffix == ".csv":
            return self._read_csv(**kwargs)
        elif suffix == ".json":
            return self._read_json(**kwargs)
        elif suffix == ".jsonl":
            return self._read_jsonl(**kwargs)
        else:
            raise ValueError(f"Unsupported format: {suffix}")

    def get_row_count(self) -> int:
        """Return raw row count without loading the whole file."""
        suffix = self.source_path.suffix.lower()
        if suffix == ".csv":
            with open(self.source_path, encoding=self.encoding) as f:
                return sum(1 for _ in f) - 1  # subtract header
        return len(self.extract())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_source(self) -> None:
        if not self.source_path.exists():
            raise FileNotFoundError(f"Source not found: {self.source_path}")
        if self.source_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{self.source_path.suffix}'. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )

    def _read_csv(self, **kwargs) -> pd.DataFrame:
        df = pd.read_csv(self.source_path, encoding=self.encoding, **kwargs)
        logger.info("Loaded %d rows from CSV", len(df))
        return df

    def _read_json(self, **kwargs) -> pd.DataFrame:
        with open(self.source_path, encoding=self.encoding) as f:
            data = json.load(f)
        df = pd.DataFrame(data if isinstance(data, list) else [data])
        logger.info("Loaded %d rows from JSON", len(df))
        return df

    def _read_jsonl(self, **kwargs) -> pd.DataFrame:
        rows = []
        with open(self.source_path, encoding=self.encoding) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        df = pd.DataFrame(rows)
        logger.info("Loaded %d rows from JSONL", len(df))
        return df
