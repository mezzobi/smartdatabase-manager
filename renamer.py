"""Safe, deterministic names for MySQL tables and columns."""
import os
import re
import unicodedata
from sqlalchemy.dialects.mysql.base import RESERVED_WORDS_MYSQL
from gemini import generate_content

BASE_RESERVED = set("add all alter analyze and as asc between by case change check column condition constraint create cross current_date current_time current_timestamp database databases default delete desc describe distinct drop each else end exists explain false fetch for foreign from fulltext grant group having high_priority if in index inner insert into is join key keys left like limit not null offset on option or order outer primary procedure references rename replace restrict right schema select set table then to true truncate union unique update use using values view when where with".split())
RESERVED = BASE_RESERVED | {word.lower() for word in RESERVED_WORDS_MYSQL}


def safe_name(raw: str, *, fallback: str = "item", used: set[str] | None = None) -> str:
    """Normalize a label to a unique lowercase identifier containing only letters/digits/_."""
    text = unicodedata.normalize("NFKD", str(raw)).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text or not text[0].isalpha():
        text = f"{fallback}_{text}" if text else fallback
    if text in RESERVED:
        text = f"{text}_data"
    used = used if used is not None else set()
    candidate = text[:60].rstrip("_") or fallback
    counter = 2
    while candidate in used or candidate in RESERVED:
        suffix = f"_{counter}"
        candidate = f"{text[:60-len(suffix)].rstrip('_')}{suffix}"
        counter += 1
    used.add(candidate)
    return candidate


def rename_columns(columns: list[str]) -> dict[str, str]:
    used: set[str] = set()
    return {str(column): safe_name(str(column), fallback="column", used=used) for column in columns}


def suggest_table_name(columns: list[str], sample_rows: list[dict] | None = None, api_key: str | None = None, sheet_name: str = "") -> str:
    """Use Gemini for a meaningful suggestion when configured; always sanitize the result."""
    suggestion = ""
    if api_key:
        try:
            suggestion = generate_content(
                "Suggest one concise, descriptive SQL table name in snake_case. Return only the name; never include SQL.",
                f"Columns: {columns[:30]}\nSample rows (up to 3): {(sample_rows or [])[:3]}\nOriginal sheet: {sheet_name}",
                api_key,
                os.getenv("GEMINI_NAME_MODEL", os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash")),
                max_output_tokens=40,
            ).splitlines()[0]
        except Exception:
            suggestion = ""
    if not suggestion:
        labels = " ".join(columns)
        suggestion = sheet_name if sheet_name and sheet_name.lower() not in {"sheet1", "sheet 1", "data"} else labels
    return safe_name(suggestion, fallback="imported_data")
