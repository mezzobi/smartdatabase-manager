"""On-demand analysis helpers that operate on bounded table reads."""
import pandas as pd
from sqlalchemy.engine import Engine
from db import read_table


def analyse_table(engine: Engine, table: str, max_rows: int = 100_000) -> dict:
    frame = read_table(engine, table, limit=max_rows)
    numeric = frame.select_dtypes(include="number")
    return {
        "rows_analysed": len(frame),
        "columns": len(frame.columns),
        "nulls": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "summary": frame.describe(include="all").transpose().fillna("").to_dict(orient="index"),
        "correlations": numeric.corr(numeric_only=True).round(4).to_dict() if len(numeric.columns) > 1 else {},
        "value_counts": {col: frame[col].value_counts(dropna=False).head(20).to_dict() for col in frame.select_dtypes(exclude="number").columns[:5]},
    }


def value_counts(engine: Engine, table: str, column: str, limit: int = 20) -> pd.DataFrame:
    frame = read_table(engine, table, limit=100_000, columns=[column])
    return frame[column].value_counts(dropna=False).head(limit).rename_axis(column).reset_index(name="count")
