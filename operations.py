"""Parameterized table operations; all identifiers are checked against live schema."""
from __future__ import annotations
import math
from pathlib import Path
import pandas as pd
from sqlalchemy import Column, MetaData, Table, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.sql.sqltypes import BigInteger, Boolean, Date, Float, Integer, Numeric, Text
from db import get_columns, list_tables, quote, validate_identifier, read_table
from cleaner import is_null_token


def _assert_table(engine: Engine, table: str) -> list[str]:
    columns = get_columns(engine, table)
    return columns


def add_column(engine: Engine, table: str, column: str, sql_type: str = "TEXT") -> None:
    _assert_table(engine, table)
    validate_identifier(column)
    allowed = {"TEXT": "TEXT", "INTEGER": "BIGINT", "FLOAT": "DOUBLE", "DATE": "DATE", "BOOLEAN": "BOOLEAN"}
    if sql_type.upper() not in allowed:
        raise ValueError("Type must be TEXT, INTEGER, FLOAT, DATE, or BOOLEAN")
    if column in get_columns(engine, table):
        raise ValueError(f"Column '{column}' already exists")
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {quote(engine, table)} ADD COLUMN {quote(engine, column)} {allowed[sql_type.upper()]} NULL"))


def add_row(engine: Engine, table: str, values: dict[str, object]) -> None:
    columns = _assert_table(engine, table)
    if not values or any(key not in columns for key in values):
        raise ValueError("Provide values for one or more valid columns")
    keys = list(values)
    sql = f"INSERT INTO {quote(engine, table)} ({', '.join(quote(engine, k) for k in keys)}) VALUES ({', '.join(':p'+str(i) for i in range(len(keys)))})"
    with engine.begin() as conn:
        conn.execute(
            text(sql),
            {
                f"p{i}": None if is_null_token(values[key]) else values[key]
                for i, key in enumerate(keys)
            },
        )


def create_table(engine: Engine, table: str, columns: dict[str, str]) -> None:
    validate_identifier(table)
    if table in list_tables(engine):
        raise ValueError(f"Table '{table}' already exists")
    if not columns:
        raise ValueError("Provide at least one column")
    allowed_types = {
        "TEXT": Text,
        "INTEGER": BigInteger,
        "FLOAT": Float,
        "DATE": Date,
        "BOOLEAN": Boolean,
    }
    definitions = []
    for name, sql_type in columns.items():
        validate_identifier(name)
        if not isinstance(sql_type, str):
            raise ValueError("Column types must be TEXT, INTEGER, FLOAT, DATE, or BOOLEAN")
        column_type = allowed_types.get(sql_type.upper())
        if column_type is None:
            raise ValueError("Column types must be TEXT, INTEGER, FLOAT, DATE, or BOOLEAN")
        definitions.append(Column(name, column_type(), nullable=True))
    metadata = MetaData()
    Table(table, metadata, *definitions)
    metadata.create_all(engine)


def count_rows(engine: Engine, table: str) -> int:
    _assert_table(engine, table)
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {quote(engine, table)}")).scalar_one())


def validate_numeric_column(engine: Engine, table: str, column: str) -> None:
    _assert_table(engine, table)
    definition = next(
        (item for item in inspect(engine).get_columns(table) if item["name"] == column),
        None,
    )
    if definition is None:
        raise ValueError(f"Column '{column}' does not exist")
    if not isinstance(definition["type"], (Integer, Numeric, Float)):
        raise ValueError(f"Column '{column}' must have a numeric type for a bulk increment")


def bulk_increment(engine: Engine, table: str, column: str, amount: int | float) -> int:
    validate_numeric_column(engine, table, column)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError("Increment amount must be a number")
    if not math.isfinite(amount):
        raise ValueError("Increment amount must be finite")
    with engine.begin() as conn:
        result = conn.execute(
            text(f"UPDATE {quote(engine, table)} SET {quote(engine, column)} = {quote(engine, column)} + :amount"),
            {"amount": amount},
        )
        return int(result.rowcount or 0)


def bulk_set(engine: Engine, table: str, column: str, value: object) -> int:
    columns = _assert_table(engine, table)
    if column not in columns:
        raise ValueError(f"Column '{column}' does not exist")
    if isinstance(value, (dict, list)):
        raise ValueError("Bulk update value must be scalar")
    if is_null_token(value):
        value = None
    with engine.begin() as conn:
        result = conn.execute(
            text(f"UPDATE {quote(engine, table)} SET {quote(engine, column)} = :value"),
            {"value": value},
        )
        return int(result.rowcount or 0)


def update_values(engine: Engine, table: str, column: str, value: object, where_column: str, where_value: object) -> int:
    cols = _assert_table(engine, table)
    if column not in cols or where_column not in cols:
        raise ValueError("Invalid column")
    if is_null_token(value):
        value = None
    sql = f"UPDATE {quote(engine, table)} SET {quote(engine, column)}=:value WHERE {quote(engine, where_column)}=:where_value"
    with engine.begin() as conn:
        result = conn.execute(text(sql), {"value": value, "where_value": where_value})
        return int(result.rowcount or 0)


def count_matching(engine: Engine, table: str, column: str, value: object) -> int:
    cols = _assert_table(engine, table)
    if column not in cols:
        raise ValueError("Invalid column")
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {quote(engine, table)} WHERE {quote(engine, column)}=:value"), {"value": value}).scalar_one())


def delete_rows(engine: Engine, table: str, column: str, value: object) -> int:
    cols = _assert_table(engine, table)
    if column not in cols:
        raise ValueError("Invalid column")
    with engine.begin() as conn:
        result = conn.execute(text(f"DELETE FROM {quote(engine, table)} WHERE {quote(engine, column)}=:value"), {"value": value})
        return int(result.rowcount or 0)


def delete_column(engine: Engine, table: str, column: str) -> None:
    cols = _assert_table(engine, table)
    if column not in cols:
        raise ValueError("Invalid column")
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {quote(engine, table)} DROP COLUMN {quote(engine, column)}"))


def delete_table(engine: Engine, table: str) -> None:
    if table not in list_tables(engine):
        raise ValueError(f"Table '{table}' does not exist")
    with engine.begin() as conn:
        conn.execute(text(f"DROP TABLE {quote(engine, table)}"))


def search_records(engine: Engine, table: str, column: str, value: str, partial: bool = False, limit: int = 100) -> pd.DataFrame:
    cols = _assert_table(engine, table)
    if column not in cols:
        raise ValueError("Invalid column")
    operator = "LIKE" if partial else "="
    parameter = f"%{value}%" if partial else value
    with engine.connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM {quote(engine, table)} WHERE {quote(engine, column)} {operator} :value LIMIT :limit"), conn, params={"value": parameter, "limit": max(1, min(limit, 10000))})


def slice_table(engine: Engine, table: str, columns: list[str] | None, start: int, end: int) -> pd.DataFrame:
    if end < start:
        raise ValueError("End row must be greater than or equal to start row")
    return read_table(engine, table, limit=min(end - start + 1, 10000), offset=max(start - 1, 0), columns=columns)


def export_tables(engine: Engine, tables: list[str], directory: str | Path = ".") -> list[Path]:
    output = []
    for table in tables:
        _assert_table(engine, table)
        destination = Path(directory) / f"{table}.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        first_chunk = True
        with engine.connect() as conn:
            chunks = pd.read_sql(text(f"SELECT * FROM {quote(engine, table)}"), conn, chunksize=5000)
            for frame in chunks:
                frame.to_csv(destination, index=False, mode="w" if first_chunk else "a", header=first_chunk)
                first_chunk = False
        if first_chunk:
            pd.DataFrame(columns=get_columns(engine, table)).to_csv(destination, index=False)
        output.append(destination)
    return output
