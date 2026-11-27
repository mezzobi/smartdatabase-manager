"""Display charts from selected MySQL columns, optionally saving them when requested."""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from sqlalchemy.engine import Engine
from db import read_table, get_columns


def create_chart(engine: Engine, table: str, chart_type: str, x_column: str, y_column: str | None = None, output: str | Path | None = None) -> Path | None:
    columns = get_columns(engine, table)
    if x_column not in columns or (y_column and y_column not in columns):
        raise ValueError("Choose chart columns from the active table")
    data = read_table(engine, table, limit=10000, columns=[x_column] + ([y_column] if y_column else []))
    kind = chart_type.lower()
    fig, ax = plt.subplots(figsize=(10, 6))
    if kind == "bar":
        if y_column:
            ax.bar(data[x_column].astype(str), data[y_column])
        else:
            data[x_column].astype(str).value_counts().head(30).plot(kind="bar", ax=ax)
    elif kind == "line":
        if not y_column: raise ValueError("Line charts require an X and Y column")
        ax.plot(data[x_column], data[y_column], marker="o")
    elif kind == "pie":
        counts = data[x_column].astype(str).value_counts().head(12)
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
    elif kind == "histogram":
        data[x_column].dropna().plot(kind="hist", bins=20, ax=ax)
    elif kind == "scatter":
        if not y_column: raise ValueError("Scatter plots require an X and Y column")
        ax.scatter(data[x_column], data[y_column], alpha=0.7)
    else:
        raise ValueError("Chart type must be bar, line, pie, histogram, or scatter")
    if kind != "pie":
        ax.set_xlabel(x_column)
        if y_column: ax.set_ylabel(y_column)
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    destination = Path(output) if output is not None else None
    try:
        if destination is not None:
            fig.savefig(destination, dpi=150)
        plt.show(block=True)
    finally:
        plt.close(fig)
    return destination
