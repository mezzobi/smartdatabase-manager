"""Configuration loading for SmartData Manager."""
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    mysql_host: str
    mysql_user: str
    mysql_password: str
    mysql_database: str
    gemini_api_key: str = ""
    mysql_readonly_user: str | None = None
    mysql_readonly_password: str | None = None
    mysql_port: int = 3306

    @classmethod
    def from_env(cls, dotenv_path: str | Path = ".env") -> "Settings":
        load_dotenv(dotenv_path=dotenv_path)
        required = ("MYSQL_HOST", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")
        missing = [key for key in required if key not in os.environ or not str(os.environ[key]).strip()]
        if missing:
            raise RuntimeError("Missing required .env settings: " + ", ".join(missing))
        try:
            mysql_port = int(os.getenv("MYSQL_PORT", "3306"))
        except ValueError as exc:
            raise RuntimeError("MYSQL_PORT must be an integer") from exc
        if not 1 <= mysql_port <= 65535:
            raise RuntimeError("MYSQL_PORT must be between 1 and 65535")
        return cls(
            mysql_host=os.environ["MYSQL_HOST"],
            mysql_user=os.environ["MYSQL_USER"],
            mysql_password=os.environ["MYSQL_PASSWORD"],
            mysql_database=os.environ["MYSQL_DATABASE"],
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            mysql_readonly_user=os.getenv("MYSQL_READONLY_USER") or None,
            mysql_readonly_password=os.getenv("MYSQL_READONLY_PASSWORD"),
            mysql_port=mysql_port,
        )
