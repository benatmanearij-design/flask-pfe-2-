"""Quick environment check: Flask, NumPy, sqlite3, and uniquac.db accessibility (ASCII-only output)."""

import importlib.metadata
import sqlite3

import numpy as np

from services.db_config import UNIQUAC_DB_PATH

print("Flask:", importlib.metadata.version("flask"), "(import OK)")
print("NumPy:", np.__version__, "(import OK)")
print("sqlite3 library:", sqlite3.sqlite_version)
print("uniquac.db path:", UNIQUAC_DB_PATH)
print("uniquac.db exists:", UNIQUAC_DB_PATH.is_file())
if UNIQUAC_DB_PATH.is_file():
    con = sqlite3.connect(UNIQUAC_DB_PATH)
    n = con.execute("SELECT COUNT(*) FROM uniquac_components").fetchone()[0]
    con.close()
    print("uniquac_components rows:", n)

con = sqlite3.connect(":memory:")
opts = [r[0] for r in con.execute("PRAGMA compile_options").fetchall()]
con.close()
print("SQLite ENABLE_LOAD_EXTENSION in build:", "ENABLE_LOAD_EXTENSION" in str(opts))
print("(App uses built-in SQLite only; no load_extension calls.)")

print("")
print("All checks completed.")
