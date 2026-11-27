"""Import planning and transactional loading of cleaned files into MySQL."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging
import pandas as pd
from sqlalchemy.engine import Engine
from cleaner import CleanReport, clean_dataframe, read_workbook
from db import dataframe_sql_types, list_tables, validate_identifier
from renamer import rename_columns, suggest_table_name
from renamer import RESERVED

logger = logging.getLogger(__name__)


@dataclass
class ImportItem:
    path: Path
    source_name: str
    frame: pd.DataFrame
    report: CleanReport
    suggested_table: str
    column_map: dict[str, str]
    metadata: dict


def prepare_files(paths: list[str], api_key: str | None = None) -> list[ImportItem]:
    items: list[ImportItem] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        for source_name, raw, metadata in read_workbook(path):
            cleaned, report = clean_dataframe(raw, metadata)
            col_map = rename_columns([str(c) for c in cleaned.columns])
            cleaned = cleaned.rename(columns=col_map)
            sample = cleaned.head(3).to_dict(orient="records")
            table_name = suggest_table_name(list(cleaned.columns), sample, api_key, source_name)
            items.append(ImportItem(path, source_name, cleaned, report, table_name, col_map, metadata))
    return items


def load_items(engine: Engine, items: list[ImportItem], names: list[str]) -> list[str]:
    """Create tables after user confirmation; on any failure, roll back all DB changes."""
    if len(items) != len(names):
        raise ValueError("Each import item needs exactly one table name")
    for name in names:
        validate_identifier(name)
        if name in RESERVED:
            raise ValueError(f"Unsafe SQL table identifier: {name!r}")
    for item in items:
        for column in item.frame.columns:
            validate_identifier(str(column))
            if str(column) in RESERVED:
                raise ValueError(f"Unsafe SQL column identifier: {str(column)!r}")
    existing = set(list_tables(engine))
    if any(name in existing for name in names) or len(set(names)) != len(names):
        raise ValueError("Table names must be unique and cannot overwrite an existing table")
    with engine.begin() as conn:
        for item, table_name in zip(items, names):
            if item.frame.empty or len(item.frame.columns) == 0:
                logger.warning("Skipping empty import from %s", item.path)
                continue
            item.frame.to_sql(table_name, conn, if_exists="fail", index=False, dtype=dataframe_sql_types(item.frame), method="multi", chunksize=500)
    return [name for item, name in zip(items, names) if not item.frame.empty and len(item.frame.columns) > 0]
