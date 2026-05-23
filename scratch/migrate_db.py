import sqlite3
from pathlib import Path

DB_PATH = Path("uniquac.db")

def migrate_antoine():
    if not DB_PATH.exists():
        print("Database not found")
        return
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create antoine_constants table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS antoine_constants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            liquid_name TEXT UNIQUE NOT NULL,
            cas TEXT,
            A REAL NOT NULL,
            B REAL NOT NULL,
            C REAL NOT NULL,
            base REAL DEFAULT 10.0,
            Tmin_K REAL,
            Tmax_K REAL,
            pressure_unit TEXT DEFAULT 'Pa',
            temperature_unit TEXT DEFAULT 'K',
            source TEXT,
            notes TEXT
        )
    """)
    
    # Get data from uniquac_components
    cursor.execute("SELECT name, antoine_a, antoine_b, antoine_c, tmin, tmax FROM uniquac_components")
    rows = cursor.fetchall()
    
    count = 0
    for name, a, b, c, tmin, tmax in rows:
        if a is None or b is None or c is None:
            continue
            
        # Convert mmHg/Celsius to Pa/Kelvin
        # log10(P_mmhg) = A - B/(T_C + C)
        # log10(P_pa) = (A + 2.1249) - B/(T_K - 273.15 + C)
        # So A_new = A + 2.1249, B_new = B, C_new = C - 273.15
        
        a_new = a + 2.124939 # log10(133.322)
        b_new = b
        c_new = c - 273.15
        
        # tmin/tmax are already in Kelvin in uniquac_components?
        # Let's check services/create.py: "Water - Antoine constants valid 273-373 K"
        # Yes, they seem to be in Kelvin.
        
        try:
            cursor.execute("""
                INSERT OR REPLACE INTO antoine_constants 
                (liquid_name, A, B, C, base, Tmin_K, Tmax_K, pressure_unit, temperature_unit, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, a_new, b_new, c_new, 10.0, tmin, tmax, 'Pa', 'K', 'Migrated from uniquac_components'))
            count += 1
        except Exception as e:
            print(f"Error inserting {name}: {e}")
            
    conn.commit()
    conn.close()
    print(f"Successfully migrated {count} components to antoine_constants")

if __name__ == "__main__":
    migrate_antoine()
