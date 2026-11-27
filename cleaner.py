"""File decoding, tabular cleaning, and conservative column type inference."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import io
import logging
import re
from typing import Any
import pandas as pd

logger = logging.getLogger(__name__)
NULL_TOKENS = {
    "", "n/a", "na", "null", "none", "-", "nan",
    "unknown", "error", "erroe", "not found",
}
CURRENCY_RE = re.compile(r"[$£€¥,\s]")


def is_null_token(value: Any) -> bool:
    return isinstance(value, str) and value.strip().casefold() in NULL_TOKENS


@dataclass
class CleanReport:
    rows_read: int
    rows_after_cleaning: int
    empty_rows_removed: int = 0
    empty_columns_removed: int = 0
    duplicates_found: int = 0
    nulls_normalized: int = 0
    numeric_values_parsed: int = 0
    dates_parsed: int = 0
    encoding: str | None = None
    delimiter: str | None = None
    notes: list[str] | None = None


def _cell_kind(value: str) -> str:
    value = value.strip()
    if not value:
        return "empty"
    if re.fullmatch(r"[-+]?[$£€¥]?\(?\d[\d,]*(?:\.\d+)?\)?%?", value):
        return "number"
    if re.search(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", value, re.I):
        return "date"
    return "text"


def _has_header(sample: str, delimiter: str) -> bool:
    """Heuristically distinguish a label row from repeated data types in the first two rows."""
    rows = [row for row in csv.reader(io.StringIO(sample), delimiter=delimiter) if any(cell.strip() for cell in row)][:3]
    if len(rows) < 2 or len(rows[0]) != len(rows[1]):
        return True
    first = [_cell_kind(cell) for cell in rows[0]]
    second = [_cell_kind(cell) for cell in rows[1]]
    compared = [(a, b) for a, b in zip(first, second) if a != "empty" and b != "empty"]
    if not compared:
        return True
    same_ratio = sum(a == b for a, b in compared) / len(compared)
    # Headerless files usually repeat numeric/date types by column; typical label rows do not.
    first_has_data_type = any(kind in {"number", "date"} for kind in first)
    return not (first_has_data_type and same_ratio >= 0.7)


def _read_csv(path: Path) -> tuple[pd.DataFrame, str, str, bool]:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                sample = handle.read(8192)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
            header_present = _has_header(sample, delimiter)
            frame = pd.read_csv(path, encoding=encoding, sep=delimiter, engine="python", header=0 if header_present else None)
            if not header_present:
                frame.columns = [f"column_{i + 1}" for i in range(len(frame.columns))]
            return frame, encoding, delimiter, header_present
        except (UnicodeDecodeError, pd.errors.ParserError, csv.Error, OSError) as exc:
            last_error = exc
    raise ValueError(f"Could not read CSV {path}: {last_error}")


def read_workbook(path: str | Path) -> list[tuple[str, pd.DataFrame, dict[str, Any]]]:
    """Read each CSV or workbook sheet and return (source name, frame, read metadata)."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame, encoding, delimiter, has_header = _read_csv(path)
        return [(path.stem, frame, {"encoding": encoding, "delimiter": delimiter, "header_detected": has_header})]
    if suffix not in {".xlsx", ".xls"}:
        raise ValueError(f"Unsupported file type '{suffix}'. Choose CSV, XLSX, or XLS.")
    engine = "openpyxl" if suffix == ".xlsx" else "xlrd"
    sheets = pd.read_excel(path, sheet_name=None, engine=engine)
    return [(str(name), frame, {"encoding": None, "delimiter": None, "header_detected": True}) for name, frame in sheets.items()]


def _to_number(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    raw = str(value).strip()
    if not raw:
        return pd.NA
    negative = raw.startswith("(") and raw.endswith(")")
    is_percent = raw.endswith("%")
    cleaned = CURRENCY_RE.sub("", raw.strip("()%"))
    try:
        number = float(cleaned)
        if negative:
            number = -number
        if is_percent:
            number /= 100
        return int(number) if number.is_integer() else number
    except (ValueError, AttributeError):
        return value


def convert_series(series: pd.Series, target_type: str) -> pd.Series:
    """Convert a column to a supported import type, treating invalid values as null."""
    if target_type == "TEXT":
        return series.astype("string")
    if target_type == "INTEGER":
        numeric = pd.to_numeric(series, errors="coerce")
        is_integer = numeric.isna() | numeric.mod(1).eq(0).fillna(False)
        return numeric.where(is_integer).astype("Int64")
    if target_type == "FLOAT":
        return pd.to_numeric(series, errors="coerce").astype("Float64")
    if target_type == "DATE":
        return pd.to_datetime(series, errors="coerce", format="mixed")
    if target_type == "BOOLEAN":
        mapping = {
            "true": True, "yes": True, "y": True,
            "false": False, "no": False, "n": False,
        }
        values = series.map(
            lambda value: mapping.get(str(value).strip().lower(), pd.NA)
            if pd.notna(value) else pd.NA
        )
        return values.astype("boolean")
    raise ValueError("Type must be TEXT, INTEGER, FLOAT, DATE, or BOOLEAN")


def _date_series(series: pd.Series, column_name: str) -> tuple[pd.Series, bool]:
    non_null = series.dropna()
    if non_null.empty:
        return series, False
    name_suggests_date = any(token in column_name.lower() for token in ("date", "time", "month", "year"))
    sample = non_null.astype(str).head(100)
    pattern_hits = sum(bool(re.search(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", s, re.I)) for s in sample)
    if not name_suggests_date and pattern_hits / max(len(sample), 1) < 0.75:
        return series, False
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=False)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce", dayfirst=False)
    valid_ratio = parsed.notna().sum() / max(series.notna().sum(), 1)
    if valid_ratio >= 0.75:
        return parsed, True
    return series, False


def clean_dataframe(frame: pd.DataFrame, metadata: dict[str, Any] | None = None) -> tuple[pd.DataFrame, CleanReport]:
    """Normalize whitespace/nulls, drop empty axes, infer common types, and report duplicates."""
    data = frame.copy()
    original_rows = len(data)
    notes: list[str] = []
    if (metadata or {}).get("header_detected") is False:
        notes.append("No header row detected; generated column names.")
    if not all(isinstance(col, str) for col in data.columns):
        data.columns = [str(col) for col in data.columns]
    data.columns = [str(col).strip() if str(col).strip() else f"column_{i + 1}" for i, col in enumerate(data.columns)]
    before_cols = len(data.columns)
    nulls_normalized = 0
    for column in list(data.columns):
        series = data[column]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            stripped = series.map(lambda x: x.strip() if isinstance(x, str) else x)
            is_null = stripped.map(is_null_token)
            nulls_normalized += int(is_null.sum())
            data[column] = stripped.mask(is_null, pd.NA)
    data = data.dropna(axis=1, how="all")
    empty_columns_removed = before_cols - len(data.columns)
    if data.empty and len(data.columns) == 0:
        report = CleanReport(original_rows, 0, empty_rows_removed=original_rows, empty_columns_removed=empty_columns_removed, nulls_normalized=nulls_normalized, notes=notes)
        return data, report

    empty_rows = data.isna().all(axis=1)
    empty_rows_removed = int(empty_rows.sum())
    data = data.loc[~empty_rows].copy()
    duplicates = int(data.duplicated(keep=False).sum())
    numeric_count = 0
    dates_count = 0
    for column in data.columns:
        series = data[column]
        non_null = series.dropna()
        if non_null.empty:
            continue
        if pd.api.types.is_bool_dtype(series):
            continue
        lowered = non_null.astype(str).str.strip().str.lower()
        if lowered.isin({"true", "false", "yes", "no", "y", "n"}).all():
            mapping = {"true": True, "yes": True, "y": True, "false": False, "no": False, "n": False}
            data[column] = series.map(lambda x: mapping.get(str(x).strip().lower(), pd.NA) if pd.notna(x) else pd.NA).astype("boolean")
            continue
        date_values, is_date = _date_series(series, str(column))
        if is_date:
            data[column] = date_values
            dates_count += int(date_values.notna().sum())
            continue
        converted = series.map(_to_number)
        converted_non_null = converted.dropna()
        if len(converted_non_null) == len(non_null) and len(non_null) and all(isinstance(x, (int, float)) for x in converted_non_null):
            numeric_count += len(non_null)
            data[column] = pd.to_numeric(converted, errors="coerce")
    report = CleanReport(
        rows_read=original_rows, rows_after_cleaning=len(data), empty_rows_removed=empty_rows_removed,
        empty_columns_removed=empty_columns_removed, duplicates_found=duplicates,
        nulls_normalized=nulls_normalized, numeric_values_parsed=numeric_count, dates_parsed=dates_count,
        encoding=(metadata or {}).get("encoding"), delimiter=(metadata or {}).get("delimiter"), notes=notes,
    )
    return data.reset_index(drop=True), report
