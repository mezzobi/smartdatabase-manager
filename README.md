# SmartData Manager

A Python 3.10+ terminal application for importing, cleaning, managing, analysing, charting, and querying CSV/XLS/XLSX data in MySQL. The database is created on startup if needed; the application does not create application tables until a user confirms an import.

## Setup

1. Install Python 3.10 or newer and a running MySQL server. The configured MySQL user needs permission to create the configured database and tables.
2. From this folder, create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`, and `GEMINI_API_KEY`. Optionally set `GEMINI_NAME_MODEL` and `GEMINI_CHAT_MODEL` (defaults to `gemini-3.6-flash`). For stronger isolation, also set `MYSQL_READONLY_USER` and `MYSQL_READONLY_PASSWORD` for an account granted `SELECT` only on the app database. Keep `.env` private (it is git-ignored).
4. Start the CLI:

   ```bash
   python main.py
   ```

The MySQL database is created if absent and starts without tables or data. The main menu appears before a table is selected; table-specific actions prompt for a table after you choose the action. No CSV or Excel datasets are bundled; use menu option 11 to import your own file paths (separate multiple paths with commas). Each Excel sheet becomes its own import candidate. Review the detected column types, optionally correct a type or rename columns, then confirm the table names and load.

## Features

- CSV encoding/delimiter detection and XLS/XLSX sheet import.
- Whitespace/null normalization (including placeholders such as `unknown`, `error`, and `not found`) during import, blank row/column removal, type inference, currency/comma-number parsing, mixed date parsing, and duplicate reporting.
- Sanitized snake_case table/column names, collision handling, preview and confirmation.
- Paginated browsing with an option to show only fully populated rows, row/column/table edits, size, slicing, search, summaries, null/duplicate analysis, correlations, value counts, charts, and CSV export. Date/time values in displayed tables are shown as dates.
- Optional Gemini-assisted table naming and data Q&A. Common questions are answered locally without Gemini: list tables/columns, count rows/categories, find most-common or distinct values, count missing values, calculate numeric sum/average/min/max, and summarize a table or attendance percentage. Unsupported or ambiguous questions continue to Gemini. The read-only chatbot displays its proposed SQL before execution and only permits single SELECT queries. Menu option 16 adds an action assistant that can add/update/delete selected records, manage columns, and create/delete individual tables after confirmation. It can also increment a numeric column or set a column value across every row, with a row-count preview, confirmation, and typed table-name check. It never performs bulk table deletion. Gemini receives schemas and up to three sample records per table.

## Safety notes

Values are passed as bound parameters. Identifiers are normalized/validated and checked against the live schema before use. The action assistant uses allowlisted database operations rather than executing generated write-SQL; every change requires confirmation, and bulk updates additionally require typing the table name. Table deletion requires selecting a table and confirming the prompt. Bulk deletion of all tables is not supported. Database modifications use SQLAlchemy transactions. Destructive row/column/table operations are irreversible in this version; export a backup first if needed. The read-only chatbot uses a separate engine with read-only transactions and accepts optional `MYSQL_READONLY_USER` / `MYSQL_READONLY_PASSWORD` credentials. For database-enforced read-only protection, grant that account `SELECT` only on the app database.

The data analysis and charting views currently read at most 100,000 rows; table-size row counts/disk sizes are MySQL estimates and in-memory size is extrapolated from up to 10,000 sample rows. XLS import uses `xlrd` and XLSX uses `openpyxl`.

## Testing

Run the unit tests (the cleaner and name-normalization tests do not require MySQL or a Gemini API key):

```bash
pytest -q
```

The integration tests create temporary files in the test run; the project ships with no data files.

## Modules

`config.py`, `db.py`, `importer.py`, `cleaner.py`, `renamer.py`, `operations.py`, `analysis.py`, `charts.py`, `chatbot.py`, and `main.py`.
