"""Project-root path to uniquac.db (independent of process current working directory)."""

from pathlib import Path

UNIQUAC_DB_PATH = Path(__file__).resolve().parent.parent / "uniquac.db"
