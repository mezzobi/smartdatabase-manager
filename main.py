"""Interactive terminal application for SmartData Manager."""
from __future__ import annotations
from datetime import date, datetime
import json
import logging
from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.prompt import Prompt, IntPrompt, Confirm
from rich.table import Table
from config import Settings
from db import connect, list_tables, get_columns, read_table, table_size
from importer import prepare_files, load_items
from cleaner import convert_series
import operations
import analysis
import charts
import chatbot
from renamer import safe_name

console = Console()
logging.basicConfig(filename="smartdata.log", level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _format_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    return str(value)


def show_frame(frame: pd.DataFrame, title: str = "Results") -> None:
    table = Table(title=title, show_lines=False)
    for column in frame.columns:
        table.add_column(str(column), overflow="fold")
    for row in frame.itertuples(index=False, name=None):
        table.add_row(*(_format_cell(value) for value in row))
    console.print(table)


def choose_table(engine, active: str | None = None) -> str | None:
    tables = list_tables(engine)
    if not tables:
        console.print("[yellow]No tables yet. Use import to add data.[/yellow]")
        return None
    if active in tables:
        return active
    for i, name in enumerate(tables, 1): console.print(f"{i}. {name}")
    index = IntPrompt.ask("Choose table", default=1)
    if index < 1 or index > len(tables):
        console.print(f"[yellow]Invalid table selection. Choose a number from 1 to {len(tables)}.[/yellow]")
        return None
    return tables[index - 1]


def _column_data_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series.dtype):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series.dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series.dtype):
        return "FLOAT"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "DATE"
    return "TEXT"


def import_flow(engine, api_key: str) -> None:
    raw = Prompt.ask("Enter file paths separated by commas")
    paths = [part.strip().strip('"').strip("'") for part in raw.split(",") if part.strip()]
    try:
        items = prepare_files(paths, api_key)
        if not items:
            console.print("No sheets or files found."); return
        table = Table(title="Import preview")
        for header in ("Source", "Old -> new table", "Columns", "Rows", "Duplicates"):
            table.add_column(header)
        proposed = []
        used = set(list_tables(engine))
        for item in items:
            name = safe_name(item.suggested_table, fallback="imported_data", used=used)
            proposed.append(name)
            table.add_row(f"{item.path.name} / {item.source_name}", f"{item.source_name} -> {name}", str(len(item.frame.columns)), str(item.report.rows_after_cleaning), str(item.report.duplicates_found))
            console.print(f"Clean report: {item.path.name}/{item.source_name}: {item.report.rows_read} rows read; {item.report.rows_after_cleaning} kept; {item.report.empty_rows_removed} empty rows removed; {item.report.nulls_normalized} nulls normalized; {item.report.numeric_values_parsed} numeric values parsed; {item.report.dates_parsed} dates parsed; encoding={item.report.encoding or 'Excel'} delimiter={item.report.delimiter or 'n/a'}")
        console.print(table)
        for item in items:
            type_table = Table(title=f"Column data types: {item.source_name}")
            type_table.add_column("Column")
            type_table.add_column("Detected type")
            for column in item.frame.columns:
                type_table.add_row(str(column), _column_data_type(item.frame[column]))
            console.print(type_table)
            if not Confirm.ask("Are these data types correct?", default=True):
                while True:
                    column = Prompt.ask("Column to change (blank when finished)", default="")
                    if not column:
                        break
                    if column not in item.frame.columns:
                        console.print(f"[yellow]Unknown column '{column}'. Choose one of the listed columns.[/yellow]")
                        continue
                    target_type = Prompt.ask(
                        f"New type for '{column}'",
                        choices=["TEXT", "INTEGER", "FLOAT", "DATE", "BOOLEAN"],
                    )
                    item.frame[column] = convert_series(item.frame[column], target_type)
                    console.print(f"Converted '{column}' to {target_type}; values that could not be converted are NULL.")

        if Confirm.ask("Rename any columns?", default=False):
            for item in items:
                while True:
                    column = Prompt.ask(
                        f"Column to rename in {item.source_name} (blank when finished)",
                        default="",
                    )
                    if not column:
                        break
                    if column not in item.frame.columns:
                        console.print(f"[yellow]Unknown column '{column}'. Choose one of: {', '.join(item.frame.columns)}[/yellow]")
                        continue
                    new_name = Prompt.ask(f"New name for '{column}'")
                    used_columns = {str(name) for name in item.frame.columns if name != column}
                    revised = safe_name(new_name, fallback="column", used=used_columns)
                    item.frame = item.frame.rename(columns={column: revised})
                    console.print(f"Renamed '{column}' to '{revised}'.")
        names = []
        used_names = set(list_tables(engine))
        for item, default in zip(items, proposed):
            name = Prompt.ask(f"Confirm/edit table name for {item.source_name}", default=default)
            names.append(safe_name(name, fallback="imported_data", used=used_names))
        if Confirm.ask("Create these MySQL tables and load the rows?", default=False):
            loaded = load_items(engine, items, names)
            console.print(f"Imported tables: {', '.join(loaded) if loaded else 'none (all sheets were empty)'}")
    except Exception as exc:
        logging.exception("Import failed")
        console.print(f"[red]Import failed: {exc}[/red]")


def _assistant_field(action: dict, name: str) -> str:
    value = action.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Gemini action is missing a valid '{name}'")
    return value.strip()


def _assistant_scalar(action: dict, name: str):
    value = action.get(name)
    if isinstance(value, (dict, list)):
        raise ValueError(f"Gemini action field '{name}' must be a scalar value")
    return value


def ai_assistant_flow(
    engine, ai_engine, api_key: str, active_table: str | None = None
) -> None:
    if not api_key:
        console.print("Set GEMINI_API_KEY in .env to enable Gemini assistance.")
        return
    if not list_tables(engine):
        console.print("No tables yet. Import a CSV or Excel file first (option 11).")
        return

    history = []
    while True:
        try:
            question = Prompt.ask("Ask the AI assistant (or 'back')")
        except (KeyboardInterrupt, EOFError):
            console.print("\nReturning to the main menu.")
            return
        if question.lower() == "back":
            return
        try:
            local_response = chatbot.answer_local_question(
                question, ai_engine, active_table
            )
            if local_response is not None:
                console.print(local_response)
                history.extend([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": local_response},
                ])
                continue
            context = chatbot.schema_context(ai_engine)
            proposal = chatbot.ask_assistant(question, context, api_key, history)
            action_type = proposal["action"]
            message = proposal.get("message")
            if isinstance(message, str) and message.strip():
                console.print(message.strip())

            if action_type == "respond":
                pass
            elif action_type == "query":
                query = _assistant_field(proposal, "query")
                console.print("[bold]Gemini SQL:[/bold]")
                console.print(query)
                if Confirm.ask("Run this read-only query?", default=False):
                    show_frame(chatbot.run_select(ai_engine, query), "AI query results")
            else:
                table = _assistant_field(proposal, "table")
                existing_tables = list_tables(engine)
                if action_type == "create_table":
                    if table in existing_tables:
                        raise ValueError(f"Table '{table}' already exists")
                elif table not in existing_tables:
                    raise ValueError(f"Table '{table}' does not exist")

                if action_type == "insert_row":
                    values = proposal.get("values")
                    if not isinstance(values, dict) or not values or any(
                        not isinstance(key, str) or isinstance(value, (dict, list))
                        for key, value in values.items()
                    ):
                        raise ValueError("Gemini must provide scalar values for one or more valid columns")
                    console.print(f"Insert into '{table}': {values}")
                    if Confirm.ask("Insert this row?", default=False):
                        operations.add_row(engine, table, values)
                        console.print("Row inserted.")
                elif action_type in {"bulk_increment", "bulk_set"}:
                    if proposal.get("scope") != "all_rows":
                        raise ValueError("Bulk updates must explicitly target all rows")
                    column = _assistant_field(proposal, "column")
                    row_count = operations.count_rows(engine, table)
                    if action_type == "bulk_increment":
                        amount = _assistant_scalar(proposal, "amount")
                        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                            raise ValueError("Bulk increment amount must be numeric")
                        operations.validate_numeric_column(engine, table, column)
                        action_summary = f"Add {amount} to '{table}.{column}' for all {row_count} row(s)"
                    else:
                        value = _assistant_scalar(proposal, "value")
                        if column not in get_columns(engine, table):
                            raise ValueError(f"Column '{column}' does not exist in '{table}'")
                        action_summary = f"Set '{table}.{column}' to {value!r} for all {row_count} row(s)"
                    console.print(action_summary + ".")
                    if row_count and Confirm.ask("Proceed with this bulk update?", default=False):
                        confirmation = Prompt.ask(f"Type '{table}' to confirm updating every row")
                        if confirmation == table:
                            if action_type == "bulk_increment":
                                changed = operations.bulk_increment(engine, table, column, amount)
                            else:
                                changed = operations.bulk_set(engine, table, column, value)
                            console.print(f"Updated {changed} row(s).")
                        else:
                            console.print("Bulk update cancelled; the table name did not match.")
                elif action_type == "update_value":
                    column = _assistant_field(proposal, "column")
                    value = _assistant_scalar(proposal, "value")
                    where_column = _assistant_field(proposal, "where_column")
                    where_value = _assistant_scalar(proposal, "where_value")
                    if where_value is None:
                        raise ValueError("Updates need a specific, non-null matching value")
                    count = operations.count_matching(engine, table, where_column, where_value)
                    console.print(f"Update '{table}.{column}' for {count} matching row(s) to {value!r}.")
                    if count and Confirm.ask("Proceed with this update?", default=False):
                        changed = operations.update_values(engine, table, column, value, where_column, where_value)
                        console.print(f"Updated {changed} row(s).")
                elif action_type == "delete_rows":
                    where_column = _assistant_field(proposal, "where_column")
                    where_value = _assistant_scalar(proposal, "where_value")
                    if where_value is None:
                        raise ValueError("Deletes need a specific, non-null matching value")
                    count = operations.count_matching(engine, table, where_column, where_value)
                    console.print(f"This will permanently delete {count} row(s) from '{table}'.")
                    if count and Confirm.ask("Proceed with this deletion?", default=False):
                        deleted = operations.delete_rows(engine, table, where_column, where_value)
                        console.print(f"Deleted {deleted} row(s).")
                elif action_type == "add_column":
                    column = _assistant_field(proposal, "column")
                    sql_type = proposal.get("sql_type", "TEXT")
                    if not isinstance(sql_type, str):
                        raise ValueError("Column type must be text")
                    console.print(f"Add {sql_type.upper()} column '{column}' to '{table}'.")
                    if Confirm.ask("Add this column?", default=False):
                        operations.add_column(engine, table, column, sql_type)
                        console.print("Column added.")
                elif action_type == "delete_column":
                    column = _assistant_field(proposal, "column")
                    console.print(f"This permanently deletes column '{column}' and its values from '{table}'.")
                    if Confirm.ask("Delete this column?", default=False):
                        operations.delete_column(engine, table, column)
                        console.print("Column deleted.")
                elif action_type == "create_table":
                    columns = proposal.get("columns")
                    if not isinstance(columns, dict) or any(
                        not isinstance(name, str) or not isinstance(sql_type, str)
                        for name, sql_type in columns.items()
                    ):
                        raise ValueError("Gemini must provide column names and types")
                    console.print(f"Create table '{table}' with columns: {columns}")
                    if Confirm.ask("Create this table?", default=False):
                        operations.create_table(engine, table, columns)
                        console.print(f"Table '{table}' created.")
                elif action_type == "delete_table":
                    console.print(f"This permanently deletes table '{table}' and all of its data.")
                    if Confirm.ask("Delete this table?", default=False):
                        confirmation = Prompt.ask(f"Type '{table}' to confirm deletion")
                        if confirmation == table:
                            operations.delete_table(engine, table)
                            console.print(f"Table '{table}' deleted.")
                        else:
                            console.print("Table deletion cancelled; the name did not match.")

            history.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": json.dumps(proposal)},
            ])
        except Exception as exc:
            logging.exception("AI assistant action failed")
            console.print(f"[red]AI assistant error: {exc}[/red]")


def menu_loop(engine, api_key: str, ai_engine=None) -> None:
    ai_engine = ai_engine or engine
    active = None
    while True:
        console.print(f"\n[bold cyan]SmartData Manager[/bold cyan] | Active table: [bold]{active or 'none'}[/bold]")
        options = ["1 Show all data ", "2 Add a new column", "3 Add a new row", "4 Update a value", "5 Delete a row or column", "6 Show table size", "7 Slice rows/columns", "8 Search records", "9 Analyse data", "10 Create chart", "11 Import Data", "12 Export data to CSV", "13 AI chatbot (read-only)", "14 Switch active table", "15 Delete a table", "16 AI assistant (chat + actions)", "0 Save and exit"]
        for option in options: console.print(option)
        choice = IntPrompt.ask("Select", default=1)
        try:
            if choice == 0:
                console.print("Changes are committed. Closing database connection."); return
            if choice == 11:
                import_flow(engine, api_key); active = active if active in list_tables(engine) else None; continue
            if choice == 14:
                active = choose_table(engine); continue
            if choice == 15:
                tables = list_tables(engine)
                if not tables:
                    console.print("No tables to delete.")
                    continue
                table = Prompt.ask("Select a table to permanently delete", choices=tables)
                console.print(f"This permanently deletes table '{table}' and all of its data.")
                if Confirm.ask("Proceed?", default=False):
                    operations.delete_table(engine, table)
                    if active == table:
                        active = None
                    console.print(f"Table '{table}' deleted.")
                continue
            if choice == 12:
                tables = list_tables(engine)
                if not tables: continue
                scope = Prompt.ask("Export (current/all)", choices=["current", "all"], default="current")
                if scope == "current":
                    chosen = [active] if active else [Prompt.ask("Select table to export", choices=tables)]
                else:
                    chosen = tables
                paths = operations.export_tables(engine, chosen)
                console.print("Exported: " + ", ".join(str(p.resolve()) for p in paths)); continue
            if choice == 13:
                if not api_key: console.print("Set GEMINI_API_KEY in .env to enable Gemini chat."); continue
                if not list_tables(engine):
                    console.print("No tables yet. Import a CSV or Excel file first (option 11).")
                    continue
                history = []
                while True:
                    question = Prompt.ask("Ask about the data (or 'back')")
                    if question.lower() == "back": break
                    local_response = chatbot.answer_local_question(
                        question, ai_engine, active
                    )
                    if local_response is not None:
                        console.print(local_response)
                        history.extend([
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": local_response},
                        ])
                        continue
                    context = chatbot.schema_context(ai_engine)
                    try:
                        answer = chatbot.ask_gemini(question, context, api_key, history)
                        if answer.lstrip().upper().startswith("ADVICE:"):
                            console.print(answer.split(":", 1)[1].strip())
                            history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
                            continue
                        sql, explanation = chatbot.extract_query(answer)
                        console.print("[bold]Gemini SQL:[/bold]"); console.print(sql)
                        if Confirm.ask("Run this read-only query?", default=False):
                            result = chatbot.run_select(ai_engine, sql); show_frame(result, "AI query results"); console.print(explanation)
                        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
                    except Exception as exc: console.print(f"[red]Chatbot error: {exc}[/red]")
                continue
            if choice == 16:
                ai_assistant_flow(engine, ai_engine, api_key, active)
                active = active if active in list_tables(engine) else None
                continue
            if not active:
                active = choose_table(engine)
                if not active: continue
            cols = get_columns(engine, active)
            if choice == 1:
                row_filter = Prompt.ask(
                    "Show rows", choices=["all", "filled"], default="all"
                )
                page = 50; offset = 0
                while True:
                    frame = read_table(
                        engine,
                        active,
                        limit=page,
                        offset=offset,
                        filled_only=row_filter == "filled",
                    )
                    show_frame(frame, f"{active} rows {offset + 1}-{offset + len(frame)}")
                    if len(frame) < page or not Confirm.ask("Next page?", default=False): break
                    offset += page
            elif choice == 2:
                name = safe_name(Prompt.ask("New column name"), fallback="column")
                typ = Prompt.ask("Column type", choices=["TEXT", "INTEGER", "FLOAT", "DATE", "BOOLEAN"], default="TEXT")
                operations.add_column(engine, active, name, typ); console.print("Column added.")
            elif choice == 3:
                values = {col: Prompt.ask(f"{col} (leave blank for NULL)") or None for col in cols}
                operations.add_row(engine, active, values); console.print("Row added.")
            elif choice == 4:
                col = Prompt.ask("Column to update", choices=cols); value = Prompt.ask("New value"); where = Prompt.ask("Match rows where column", choices=cols); old = Prompt.ask("Equals value")
                count = operations.count_matching(engine, active, where, old)
                console.print(f"This will update {count} row(s).")
                if count and Confirm.ask("Proceed?", default=False): console.print(f"Updated {operations.update_values(engine, active, col, value, where, old)} row(s).")
            elif choice == 5:
                kind = Prompt.ask("Delete (row/column)", choices=["row", "column"])
                if kind == "column":
                    col = Prompt.ask("Column", choices=cols); console.print(f"This permanently deletes column '{col}' and all its values.")
                    if Confirm.ask("Proceed?", default=False): operations.delete_column(engine, active, col); console.print("Column deleted.")
                else:
                    col = Prompt.ask("Match column", choices=cols); value = Prompt.ask("Equals value"); count = operations.count_matching(engine, active, col, value)
                    console.print(f"This will delete {count} row(s).")
                    if count and Confirm.ask("Proceed?", default=False): console.print(f"Deleted {operations.delete_rows(engine, active, col, value)} row(s).")
            elif choice == 6:
                size = table_size(engine, active); console.print(f"Rows (estimate): {size['rows']:,}; columns: {len(cols)}; data: {size['data_bytes']:,} B; indexes: {size['index_bytes']:,} B; memory estimate: {size['memory_bytes_estimate']:,} B (sampled {size['memory_sample_rows']:,} rows)")
            elif choice == 7:
                start = IntPrompt.ask("Start row (1-based)", default=1); end = IntPrompt.ask("End row (inclusive)", default=50)
                selected = Prompt.ask("Columns (comma-separated, blank for all)")
                chosen = [x.strip() for x in selected.split(",") if x.strip()] or None
                show_frame(operations.slice_table(engine, active, chosen, start, end), "Table slice")
            elif choice == 8:
                col = Prompt.ask("Search column", choices=cols); value = Prompt.ask("Value"); partial = Confirm.ask("Partial text match?", default=True)
                show_frame(operations.search_records(engine, active, col, value, partial), "Search results")
            elif choice == 9:
                result = analysis.analyse_table(engine, active)
                console.print(f"Rows analysed: {result['rows_analysed']}; columns: {result['columns']}; duplicates: {result['duplicate_rows']}")
                show_frame(pd.DataFrame([{"column": k, "nulls": v} for k, v in result["nulls"].items()]), "Null counts")
                show_frame(pd.DataFrame.from_dict(result["summary"], orient="index").reset_index(names="column"), "Summary statistics")
                if result["correlations"]: show_frame(pd.DataFrame(result["correlations"]), "Correlations")
                if result["value_counts"]: console.print("Top categorical value counts: " + str(result["value_counts"]))
            elif choice == 10:
                kind = Prompt.ask("Chart type", choices=["bar", "line", "pie", "histogram", "scatter"])
                x = Prompt.ask("Category/X column", choices=cols)
                y = Prompt.ask("Y column (blank if not applicable)", default="") or None
                console.print("Opening chart window. Close it to return to the menu.")
                destination = charts.create_chart(engine, active, kind, x, y)
                if destination is not None:
                    console.print(f"Saved chart: {destination.resolve()}")
            else:
                console.print("Choose one of the listed menu numbers.")
        except Exception as exc:
            logging.exception("Menu operation failed")
            console.print(f"[red]Operation failed: {exc}[/red]")


def main() -> None:
    engine = None
    ai_engine = None
    try:
        settings = Settings.from_env()
        engine = connect(settings)
        ai_engine = connect(settings, readonly=True)
        console.print(f"Connected to MySQL database '{settings.mysql_database}'.")
        ai_key = settings.gemini_api_key
        menu_loop(engine, ai_key, ai_engine)
    except Exception as exc:
        logging.exception("Application startup/shutdown failed")
        console.print(f"[red]Startup failed: {exc}[/red]")
        raise SystemExit(1)
    finally:
        if ai_engine is not None:
            ai_engine.dispose()
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()
