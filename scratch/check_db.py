import sqlite3
from pathlib import Path

DB_PATH = Path("uniquac.db")

def check_db():
    if not DB_PATH.exists():
        print("Database not found")
        return
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [t[0] for t in cursor.fetchall()]
    print(f"Tables: {tables}")
    
    if 'uniquac_components' in tables:
        cursor.execute("PRAGMA table_info(uniquac_components)")
        print(f"Schema of uniquac_components: {cursor.fetchall()}")
        
        cursor.execute("SELECT name, antoine_a, antoine_b, antoine_c FROM uniquac_components LIMIT 5")
        print(f"Sample data: {cursor.fetchall()}")
    
    conn.close()

if __name__ == "__main__":
    check_db()
