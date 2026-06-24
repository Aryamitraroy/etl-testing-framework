"""DB Extractor — reads from any SQLAlchemy-compatible database."""

import logging
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


class DBExtractor:
    """Extracts data from a relational database via SQLAlchemy."""

    def __init__(self, connection_string: str, engine: Optional[Engine] = None):
        self.connection_string = connection_string
        self._engine = engine or create_engine(connection_string)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_table(self, table_name: str, schema: Optional[str] = None) -> pd.DataFrame:
        """Read an entire table."""
        qualified = f"{schema}.{table_name}" if schema else table_name
        logger.info("Extracting table: %s", qualified)
        return pd.read_sql_table(table_name, con=self._engine, schema=schema)

    def extract_query(self, query: str, params: Optional[dict] = None) -> pd.DataFrame:
        """Execute an arbitrary SQL query and return results."""
        logger.info("Executing query: %.80s…", query)
        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), con=conn, params=params or {})
        logger.info("Query returned %d rows", len(df))
        return df

    def get_table_count(self, table_name: str, schema: Optional[str] = None) -> int:
        """Return row count for a table (fast)."""
        qualified = f"{schema}.{table_name}" if schema else table_name
        with self._engine.connect() as conn:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {qualified}"))
            return result.scalar()

    def table_exists(self, table_name: str, schema: Optional[str] = None) -> bool:
        """Check whether a table exists in the database."""
        from sqlalchemy import inspect
        inspector = inspect(self._engine)
        tables = inspector.get_table_names(schema=schema)
        return table_name in tables

    def close(self) -> None:
        self._engine.dispose()
        logger.info("DB connection pool disposed")
