"""Gemini-powered read-only querying and confirmed database-action proposals."""
from __future__ import annotations
import json
import re
import os
import pandas as pd
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.sql.sqltypes import Float, Integer, Numeric
from cleaner import NULL_TOKENS
from db import get_columns, list_tables, quote
from gemini import generate_content
from analysis import analyse_table

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|replace|grant|revoke|call|outfile|dumpfile|load_file|sleep|benchmark|get_lock|release_lock|last_insert_id)\b|--|/\*|;|@",
    re.I,
)


def schema_context(engine: Engine, tables: list[str] | None = None) -> str:
    """Return only table schemas and three sample rows, never a full dataset."""
    selected = tables or list_tables(engine)
    chunks = []
    with engine.connect() as conn:
        for table in selected:
            columns = get_columns(engine, table)
            preview = pd.read_sql(text(f"SELECT * FROM {quote(engine, table)} LIMIT 3"), conn)
            chunks.append(f"Table {table}: columns={columns}; sample_rows={preview.to_dict(orient='records')}")
    return "\n".join(chunks)


def ask_gemini(question: str, context: str, api_key: str, history: list[dict] | None = None) -> str:
    """Ask Gemini to return one read-only SELECT statement, given schema and a few samples only."""
    system = ("You are a MySQL analytics assistant. Use only the provided schema. For requests specifically asking for "
              "data-cleaning steps or chart ideas, answer with concise advice prefixed by ADVICE: and do not return SQL. "
              "For data questions, return exactly one MySQL SELECT query followed by a short plain-language explanation "
              "after a line containing --- . Never use write operations, multiple statements, comments, file functions, "
              "or data not in the schema. Limit output to 100 rows.\n"
              "SCHEMA AND UP TO THREE SAMPLE ROWS:\n" + context)
    return generate_content(
        system,
        question,
        api_key,
        os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash"),
        history=history,
    )


def ask_assistant(question: str, context: str, api_key: str, history: list[dict] | None = None) -> dict:
    """Ask Gemini for one structured, allowlisted assistant action."""
    system = (
        "You are a database assistant for a MySQL data manager. Use only the provided schema. "
        "Return exactly one JSON object with an action and its required fields; do not use markdown. "
        "Allowed actions: respond {message}; query {query, message}; insert_row {table, values, message}; "
        "update_value {table, column, value, where_column, where_value, message}; "
        "delete_rows {table, where_column, where_value, message}; "
        "add_column {table, column, sql_type, message}; "
        "delete_column {table, column, message}; "
        "create_table {table, columns, message}; delete_table {table, message}; "
        "bulk_increment {table, column, amount, scope, message}; "
        "bulk_set {table, column, value, scope, message}. "
        "For queries, provide only one read-only SELECT. For update_value and delete_rows, always provide exactly one "
        "specific matching column and value. Use bulk_increment or bulk_set only if the user explicitly asks to "
        "change every row in one table, and set scope to all_rows. bulk_increment amount must be numeric. "
        "For table creation, "
        "columns must be a JSON object mapping names to TEXT, INTEGER, FLOAT, DATE, or BOOLEAN. "
        "Never propose deleting all tables, deleting multiple tables, or any action not listed. "
        "If the request is unsupported, ambiguous, or needs multiple operations, use respond and ask for clarification. "
        "The user will review and confirm every query or change before execution. "
        "SCHEMA AND UP TO THREE SAMPLE ROWS PER TABLE:\n" + context
    )
    answer = generate_content(
        system,
        question,
        api_key,
        os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash"),
        history=history,
        response_mime_type="application/json",
    ).strip()
    answer = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer, flags=re.I).strip()
    try:
        proposal = json.loads(answer)
    except json.JSONDecodeError as exc:
        raise ValueError("Gemini did not return a valid JSON action") from exc
    allowed = {
        "respond", "query", "insert_row", "update_value", "delete_rows",
        "add_column", "delete_column", "create_table", "delete_table",
        "bulk_increment", "bulk_set",
    }
    action_type = proposal.get("action") if isinstance(proposal, dict) else None
    if not isinstance(action_type, str) or action_type not in allowed:
        raise ValueError("Gemini returned an unsupported action")
    return proposal


def _words(value: str) -> str:
    return re.sub(r"[\W_]+", " ", value.casefold()).strip()


def _resolve_local_table(
    engine: Engine, question: str, active_table: str | None
) -> str | None:
    tables = list_tables(engine)
    mentioned = [
        table for table in tables
        if re.search(rf"(?<!\w){re.escape(_words(table))}(?!\w)", question)
    ]
    if len(mentioned) == 1:
        return mentioned[0]
    if len(mentioned) > 1:
        return None
    if active_table in tables:
        return active_table
    return tables[0] if len(tables) == 1 else None


def _mentioned_column(columns: list[str], question: str) -> str | None:
    matches = []
    for column in columns:
        phrase = _words(column)
        variants = [phrase, phrase + "s"]
        if any(
            re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", question)
            for variant in variants
        ):
            matches.append((len(phrase), column))
    if not matches:
        return None
    matches.sort(reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return None
    return matches[0][1]


def _null_token_parameters() -> tuple[list[str], str, dict[str, str]]:
    tokens = sorted(NULL_TOKENS)
    placeholders = ", ".join(f":token_{i}" for i in range(len(tokens)))
    parameters = {f"token_{i}": token for i, token in enumerate(tokens)}
    return tokens, placeholders, parameters


def _answer_category_counts(
    normalized: str,
    engine: Engine,
    table: str,
    columns: list[str],
) -> str | None:
    count_match = re.search(
        r"\b(?:number|count|counts|how many|frequency)\b.*?"
        r"\b(?:each|every|per|by)\s+([a-z][a-z0-9_]*)\b",
        normalized,
    )
    most_common = bool(re.search(
        r"\b(?:most\s+(?:common|popular|frequent)|top)\b", normalized
    ))
    if not count_match and not most_common:
        return None

    requested = count_match.group(1) if count_match else None
    column = None
    if requested:
        exact = next((name for name in columns if name.casefold() == requested), None)
        singular = requested[:-1] if requested.endswith("s") else requested
        column = exact or next(
            (name for name in columns if name.casefold() == singular), None
        )
    if column is None:
        column = _mentioned_column(columns, normalized)
    if column is None:
        return None

    quoted_column = quote(engine, column)
    category = f"TRIM(CAST({quoted_column} AS CHAR))"
    _, placeholders, parameters = _null_token_parameters()
    limit = 1 if most_common else 50
    query = text(
        f"SELECT {category} AS category, COUNT(*) AS item_count "
        f"FROM {quote(engine, table)} "
        f"WHERE {quoted_column} IS NOT NULL AND {category} <> '' "
        f"AND LOWER({category}) NOT IN ({placeholders}) "
        f"GROUP BY {category} ORDER BY item_count DESC, category LIMIT {limit}"
    )
    with engine.connect() as conn:
        counts = conn.execute(query, parameters).all()
    if not counts:
        return f"No populated values found for '{column}' in '{table}'."
    lines = [f"{value}: {count}" for value, count in counts]
    if most_common:
        return f"Most common '{column}' in '{table}': {lines[0]}"
    suffix = "\n(Showing up to 50 values.)" if len(counts) == 50 else ""
    return f"Counts for '{column}' in '{table}':\n" + "\n".join(lines) + suffix


def _answer_missing_counts(
    engine: Engine, table: str, columns: list[str], column: str | None
) -> str:
    selected = [column] if column else columns
    _, placeholders, parameters = _null_token_parameters()
    expressions = []
    for index, name in enumerate(selected):
        quoted_column = quote(engine, name)
        expression = (
            f"{quoted_column} IS NULL OR "
            f"LOWER(TRIM(CAST({quoted_column} AS CHAR))) IN ({placeholders})"
        )
        alias = quote(engine, f"missing_{index}")
        expressions.append(
            f"SUM(CASE WHEN {expression} THEN 1 ELSE 0 END) AS {alias}"
        )
    query = text(
        f"SELECT {', '.join(expressions)} FROM {quote(engine, table)}"
    )
    with engine.connect() as conn:
        result = conn.execute(query, parameters).mappings().one()
    counts = {name: int(result[f"missing_{i}"] or 0) for i, name in enumerate(selected)}
    if column:
        return f"Missing values in '{table}.{column}': {counts[column]}"
    total = sum(counts.values())
    lines = [f"{name}: {count}" for name, count in counts.items()]
    return f"Missing values in '{table}' (total {total}):\n" + "\n".join(lines)


def _answer_distinct_values(
    engine: Engine, table: str, column: str, count_only: bool
) -> str:
    quoted_column = quote(engine, column)
    category = f"TRIM(CAST({quoted_column} AS CHAR))"
    _, placeholders, parameters = _null_token_parameters()
    where = (
        f"{quoted_column} IS NOT NULL AND {category} <> '' "
        f"AND LOWER({category}) NOT IN ({placeholders})"
    )
    if count_only:
        query = text(
            f"SELECT COUNT(DISTINCT {category}) FROM {quote(engine, table)} "
            f"WHERE {where}"
        )
        with engine.connect() as conn:
            count = conn.execute(query, parameters).scalar_one()
        return f"Unique '{column}' values in '{table}': {count}"

    query = text(
        f"SELECT DISTINCT {category} AS value FROM {quote(engine, table)} "
        f"WHERE {where} ORDER BY value LIMIT 50"
    )
    with engine.connect() as conn:
        values = [row[0] for row in conn.execute(query, parameters)]
    if not values:
        return f"No populated values found for '{column}' in '{table}'."
    suffix = "\n(Showing up to 50 values.)" if len(values) == 50 else ""
    return f"Unique '{column}' values in '{table}':\n" + "\n".join(map(str, values)) + suffix


def _answer_numeric_summary(
    engine: Engine, table: str, question: str
) -> str | None:
    metric = None
    if re.search(r"\b(sum|total)\b", question):
        metric = "sum"
    elif re.search(r"\b(average|avg|mean)\b", question):
        metric = "average"
    elif re.search(r"\b(minimum|min|lowest|smallest)\b", question):
        metric = "minimum"
    elif re.search(r"\b(maximum|max|highest|largest)\b", question):
        metric = "maximum"
    if metric is None:
        return None

    definitions = inspect(engine).get_columns(table)
    numeric_columns = [
        item["name"] for item in definitions
        if isinstance(item["type"], (Integer, Float, Numeric))
    ]
    column = _mentioned_column(numeric_columns, question)
    if column is None and len(numeric_columns) == 1:
        column = numeric_columns[0]
    if column is None:
        return None

    quoted_column = quote(engine, column)
    function = {"sum": "SUM", "average": "AVG", "minimum": "MIN", "maximum": "MAX"}[metric]
    query = text(
        f"SELECT {function}({quoted_column}) FROM {quote(engine, table)}"
    )
    with engine.connect() as conn:
        value = conn.execute(query).scalar_one()
    if value is None:
        return f"No numeric values found for '{column}' in '{table}'."
    return f"{metric.capitalize()} '{column}' in '{table}': {value}"


def answer_local_question(
    question: str, engine: Engine, active_table: str | None = None
) -> str | None:
    """Answer common table and data questions locally; return None for unsupported requests."""
    normalized = question.casefold()
    words = _words(question)
    if re.search(r"\b(help|examples|what can i ask)\b", words):
        return (
            "I can answer locally: list tables/columns; count rows or categories; "
            "find missing or unique values; calculate sums, averages, minimums, "
            "and maximums; or give a table summary."
        )

    asks_for_tables = (
        re.search(r"\b(table|tables)\b", words)
        and re.search(r"\b(list|name|names|show|present|available)\b", words)
        and not re.search(r"\b(create|delete|drop|remove|add)\b", words)
    )
    if asks_for_tables:
        tables = list_tables(engine)
        return "Tables: " + ", ".join(tables) if tables else "There are no tables in the database yet."

    attendance_match = re.search(
        r"\b(\d+(?:\.\d+)?)(?:\s+\w+){0,3}\s+(?:out\s*of)\s*(\d+(?:\.\d+)?)\b"
        r"|\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\b",
        normalized,
    )
    if attendance_match and re.search(r"\b(attendance|percentage|percent)\b", words):
        completed, total = map(
            float,
            (
                attendance_match.group(1) or attendance_match.group(3),
                attendance_match.group(2) or attendance_match.group(4),
            ),
        )
        if total == 0:
            return "The total number of classes must be greater than zero."
        percentage = completed / total * 100
        return f"Attendance: {percentage:.2f}% ({completed:g} of {total:g} classes)."

    table = _resolve_local_table(engine, words, active_table)
    if table is None:
        return None
    columns = get_columns(engine, table)

    if re.search(r"\b(missing|null|empty|blank)\b", words) and re.search(
        r"\b(count|how many|number|show|list|which)\b", words
    ):
        return _answer_missing_counts(
            engine, table, columns, _mentioned_column(columns, words)
        )

    if re.search(r"\b(how many|number of|count of)\s+(columns?|fields?)\b", words):
        return f"'{table}' has {len(columns)} columns."
    if re.search(r"\b(rows?|records?|entries|transactions?)\b", words) and re.search(
        r"\b(how many|number|count|total)\b", words
    ):
        query = text(f"SELECT COUNT(*) FROM {quote(engine, table)}")
        with engine.connect() as conn:
            count = conn.execute(query).scalar_one()
        return f"'{table}' has {count} rows."
    if re.search(r"\b(columns?|fields?)\b", words) and re.search(
        r"\b(list|show|what|which|names?)\b", words
    ):
        return f"Columns in '{table}': " + ", ".join(columns)

    category_counts = _answer_category_counts(
        words, engine, table, columns
    )
    if category_counts is not None:
        return category_counts

    if re.search(r"\b(unique|distinct)\b", words):
        column = _mentioned_column(columns, words)
        if column is not None:
            count_only = bool(
                re.search(r"\b(how many|number|count)\b", words)
            )
            return _answer_distinct_values(engine, table, column, count_only)

    numeric_summary = _answer_numeric_summary(engine, table, words)
    if numeric_summary is not None:
        return numeric_summary

    if re.search(r"\b(summary|overview|statistics|stats)\b", words):
        result = analyse_table(engine, table)
        missing = sum(result["nulls"].values())
        duplicate_rows = result["duplicate_rows"]
        return (
            f"Summary for '{table}': {result['rows_analysed']} rows analyzed, "
            f"{result['columns']} columns, {missing} missing cells, "
            f"{duplicate_rows} duplicate row"
            f"{'' if duplicate_rows == 1 else 's'}."
        )
    return None


def extract_query(answer: str) -> tuple[str, str]:
    pieces = answer.split("---", 1)
    query = pieces[0].strip()
    query = re.sub(r"^```(?:sql)?\s*|\s*```$", "", query, flags=re.I).strip()
    explanation = pieces[1].strip() if len(pieces) > 1 else "Here are the matching records."
    return query, explanation


def validate_select(query: str, engine: Engine) -> str:
    """Permit a single SELECT/WITH-SELECT over known tables and bound the result size."""
    normalized = query.strip()
    if normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()
    if not normalized or FORBIDDEN.search(normalized):
        raise ValueError("Only a single, read-only SELECT query is allowed")
    if not re.match(r"^(select|with)\b", normalized, re.I):
        raise ValueError("Only SELECT queries are permitted")
    if re.search(r"\binto\b", normalized, re.I):
        raise ValueError("SELECT INTO is not permitted")
    if re.search(r"\b(union|except|intersect)\b", normalized, re.I):
        raise ValueError("Only a single SELECT statement is allowed")
    tables = list_tables(engine)
    from_names = re.findall(r"\b(?:from|join)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", normalized, re.I)
    if not from_names or any(name not in tables for name in from_names):
        raise ValueError("Query refers to an unknown or unsupported table")
    if not re.search(r"\blimit\s+\d+\b", normalized, re.I):
        normalized += " LIMIT 100"
    else:
        normalized = re.sub(r"\bLIMIT\s+(\d+)\b", lambda match: "LIMIT " + str(min(int(match.group(1)), 100)), normalized, flags=re.I)
    return normalized


def run_select(engine: Engine, query: str) -> pd.DataFrame:
    """Run validated SQL in a read-only transaction where supported by MySQL."""
    safe_query = validate_select(query, engine)
    with engine.connect() as conn:
        try:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            conn.commit()
        except OperationalError:
            conn.rollback()
        return pd.read_sql(text(safe_query), conn)
