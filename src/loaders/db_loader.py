"""DB Loader — upserts / appends DataFrames into a relational database."""

import logging
from typing import Literal, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

IfExists = Literal["fail", "replace", "append"]


class DBLoader:
    """Loads a DataFrame into a SQL table via SQLAlchemy."""

    def __init__(self, connection_string: str, engine: Optional[Engine] = None):
        self.connection_string = connection_string
        self._engine = engine or create_engine(connection_string)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        df: pd.DataFrame,
        table_name: str,
        if_exists: IfExists = "append",
        schema: Optional[str] = None,
        chunksize: int = 1000,
    ) -> int:
        """Write `df` to `table_name`; returns rows written."""
        logger.info(
            "Loading %d rows → %s.%s (if_exists=%s)",
            len(df), schema or "default", table_name, if_exists
        )
        df.to_sql(
            name=table_name,
            con=self._engine,
            schema=schema,
            if_exists=if_exists,
            index=False,
            chunksize=chunksize,
            method="multi",
        )
        logger.info("Load complete: %d rows written to %s", len(df), table_name)
        return len(df)

    def upsert(
        self,
        df: pd.DataFrame,
        table_name: str,
        key_columns: list[str],
    ) -> dict:
        """Naive upsert: delete matching keys then re-insert."""
        with self._engine.begin() as conn:
            for _, row in df.iterrows():
                where_clause = " AND ".join(f"{col} = :{col}" for col in key_columns)
                conn.execute(
                    text(f"DELETE FROM {table_name} WHERE {where_clause}"),
                    {col: row[col] for col in key_columns},
                )
            df.to_sql(table_name, con=conn, if_exists="append", index=False, method="multi")

        logger.info("Upsert complete: %d rows in %s", len(df), table_name)
        return {"upserted": len(df)}

    def close(self) -> None:
        self._engine.dispose()
