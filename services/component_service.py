"""
Shared Component Service Module
Provides component data with Antoine constants for both NRTL and UNIQUAC models
"""

import sqlite3
from typing import List, Dict

from services.db_config import UNIQUAC_DB_PATH


def get_all_components():
    """
    Fetch all components from SQLite database with Antoine constants
    
    Returns:
        List of dictionaries with component data (name, formula, antoine_a, antoine_b, antoine_c, tmin, tmax)
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, formula, antoine_a, antoine_b, antoine_c, tmin, tmax FROM uniquac_components ORDER BY name")
        components = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return components
    except Exception as e:
        print(f"Database error: {e}")
        return []


def get_component_by_name(name: str):
    """
    Fetch specific component by name from SQLite database including Antoine constants
    
    Args:
        name: Component name
        
    Returns:
        Dictionary with component data or None if not found
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, formula, antoine_a, antoine_b, antoine_c, tmin, tmax FROM uniquac_components WHERE name = ?", (name,))
        result = cursor.fetchone()
        
        conn.close()
        return dict(result) if result else None
    except Exception as e:
        print(f"Database error: {e}")
        return None


def get_uniquac_parameters(name: str):
    """
    Fetch UNIQUAC parameters for a specific component
    
    Args:
        name: Component name
        
    Returns:
        Dictionary with UNIQUAC parameters (r, q, q_prime) or None if not found
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT r, q, q_prime FROM uniquac_components WHERE name = ?", (name,))
        result = cursor.fetchone()
        
        conn.close()
        return dict(result) if result else None
    except Exception as e:
        print(f"Database error: {e}")
        return None
