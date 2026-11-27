"""MySQL engine setup and safe database helpers."""
from __future__ import annotations
import logging
import re
from typing import Any
import pandas as pd
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.sql.sqltypes import BigInteger, Boolean, DateTime, Numeric, Text
from config import Settings

logger = logging.getLogger(__name__)
IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,59}$")


def validate_identifier(name: str) -> str:
    if not IDENT_RE.fullmatch(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def create_database(settings: Settings) -> None:
    """Create target database if absent, using a server-level connection."""
    from sqlalchemy.engine import URL
    url = URL.create("mysql+mysqlconnector", username=settings.mysql_user, password=settings.mysql_password, host=settings.mysql_host, port=settings.mysql_port)
    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{validate_identifier(settings.mysql_database)}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
    finally:
        engine.dispose()


def connect(settings: Settings, *, readonly: bool = False) -> Engine:
    """Return an application engine or a separate session-read-only AI engine."""
    from sqlalchemy.engine import URL
    if not readonly:
        create_database(settings)
    user = settings.mysql_readonly_user if readonly and settings.mysql_readonly_user else settings.mysql_user
    password = settings.mysql_readonly_password if readonly and settings.mysql_readonly_user else settings.mysql_password
    url = URL.create("mysql+mysqlconnector", username=user, password=password, host=settings.mysql_host, port=settings.mysql_port, database=settings.mysql_database)
    engine = create_engine(url, pool_pre_ping=True, future=True)
    if readonly:
        @event.listens_for(engine, "connect")
        def _readonly_session(dbapi_connection: Any, connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("SET SESSION TRANSACTION READ ONLY")
            finally:
                cursor.close()
    return engine


def list_tables(engine: Engine) -> list[str]:
    return sorted(inspect(engine).get_table_names())


def get_columns(engine: Engine, table: str) -> list[str]:
    validate_identifier(table)
    if table not in list_tables(engine):
        raise ValueError(f"Table '{table}' does not exist")
    return [col["name"] for col in inspect(engine).get_columns(table)]


def quote(engine: Engine, identifier: str) -> str:
    validate_identifier(identifier)
    return engine.dialect.identifier_preparer.quote(identifier)


def read_table(
    engine: Engine,
    table: str,
    *,
    limit: int = 100,
    offset: int = 0,
    columns: list[str] | None = None,
    filled_only: bool = False,
) -> pd.DataFrame:
    actual_columns = get_columns(engine, table)
    selected = columns or actual_columns
    if not selected or any(col not in actual_columns for col in selected):
        raise ValueError("Select valid columns from the active table")
    qcols = ", ".join(quote(engine, c) for c in selected)
    where = ""
    if filled_only:
        conditions = []
        for column in actual_columns:
            quoted_column = quote(engine, column)
            conditions.append(
                f"{quoted_column} IS NOT NULL "
                f"AND TRIM(CAST({quoted_column} AS CHAR)) <> ''"
            )
        where = " WHERE " + " AND ".join(conditions)
    sql = f"SELECT {qcols} FROM {quote(engine, table)}{where} LIMIT :limit OFFSET :offset"
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params={"limit": max(1, min(limit, 10000)), "offset": max(0, offset)})


def dataframe_sql_types(frame: pd.DataFrame) -> dict[str, Any]:
    """Map inferred pandas dtypes to conservative SQLAlchemy column types."""
    result = {}
    for col in frame.columns:
        dtype = frame[col].dtype
        if pd.api.types.is_bool_dtype(dtype):
            from sqlalchemy.sql.sqltypes import Boolean
            result[col] = Boolean()
        elif pd.api.types.is_integer_dtype(dtype):
            result[col] = BigInteger()
        elif pd.api.types.is_float_dtype(dtype):
            result[col] = Numeric(18, 4)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            result[col] = DateTime()
        else:
            result[col] = Text()
    return result


def table_size(engine: Engine, table: str) -> dict[str, int]:
    validate_identifier(table)
    if table not in list_tables(engine):
        raise ValueError(f"Table '{table}' does not exist")
    with engine.connect() as conn:
        row = conn.execute(text("SELECT TABLE_ROWS, DATA_LENGTH, INDEX_LENGTH FROM information_schema.TABLES WHERE TABLE_SCHEMA=:db AND TABLE_NAME=:table"), {"db": engine.url.database, "table": table}).mappings().first()
        preview = pd.read_sql(text(f"SELECT * FROM {quote(engine, table)} LIMIT 10000"), conn)
    estimated_rows = int(row["TABLE_ROWS"] or 0) if row else 0
    sample_rows = len(preview)
    sample_memory = int(preview.memory_usage(index=True, deep=True).sum())
    estimated_memory = int(sample_memory * estimated_rows / sample_rows) if sample_rows and estimated_rows else sample_memory
    return {
        "rows": estimated_rows,
        "data_bytes": int(row["DATA_LENGTH"] or 0) if row else 0,
        "index_bytes": int(row["INDEX_LENGTH"] or 0) if row else 0,
        "memory_bytes_estimate": estimated_memory,
        "memory_sample_rows": sample_rows,
    }
