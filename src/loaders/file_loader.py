"""File Loader — writes DataFrames to CSV / JSON / Parquet."""

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

logger = logging.getLogger(__name__)

OutputFormat = Literal["csv", "json", "parquet"]


class FileLoader:
    """Loads a transformed DataFrame to flat files."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        df: pd.DataFrame,
        filename: str,
        fmt: OutputFormat = "csv",
        overwrite: bool = True,
    ) -> Path:
        """Write `df` to `output_dir/filename`."""
        path = self.output_dir / filename
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists: {path}")

        logger.info("Loading %d rows → %s (%s)", len(df), path, fmt)

        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "json":
            df.to_json(path, orient="records", lines=True)
        elif fmt == "parquet":
            df.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

        logger.info("Write complete: %s", path)
        return path

    def load_partitioned(
        self,
        df: pd.DataFrame,
        partition_col: str,
        base_name: str,
        fmt: OutputFormat = "csv",
    ) -> list[Path]:
        """Write one file per partition value."""
        written = []
        for value, group in df.groupby(partition_col):
            safe_val = str(value).replace("/", "_")
            filename = f"{base_name}_{safe_val}.{fmt}"
            written.append(self.load(group, filename, fmt))
        return written
