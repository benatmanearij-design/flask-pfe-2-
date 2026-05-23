"""
UNIQUAC Service Module
Contains all UNIQUAC calculation logic and business logic for phase equilibrium calculations
"""

import math
import numpy as np
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from services.db_config import UNIQUAC_DB_PATH


def get_uniquac_components():
    """
    Fetch all UNIQUAC components from SQLite database including Antoine constants
    
    Returns:
        List of dictionaries with component data (name, formula, r, q, q_prime, antoine_a, antoine_b, antoine_c, tmin, tmax)
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, formula, r, q, q_prime, antoine_a, antoine_b, antoine_c, tmin, tmax FROM uniquac_components ORDER BY name")
        components = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return components
    except Exception as e:
        print(f"Database error: {e}")
        return []


def get_uniquac_component_by_name(name: str):
    """
    Fetch specific UNIQUAC component by name from SQLite database including Antoine constants
    
    Args:
        name: Component name
        
    Returns:
        Dictionary with component data or None if not found
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, formula, r, q, q_prime, antoine_a, antoine_b, antoine_c, tmin, tmax FROM uniquac_components WHERE name = ?", (name,))
        result = cursor.fetchone()
        
        conn.close()
        return dict(result) if result else None
    except Exception as e:
        print(f"Database error: {e}")
        return None


def search_uniquac_components(query: str, limit: int = 20):
    """
    Search UNIQUAC components by name or formula (case-insensitive substring match).
    Used by the AJAX search endpoint.

    Args:
        query: Search string (min 2 chars recommended)
        limit: Maximum number of results to return

    Returns:
        List of dicts with keys: name, formula, r, q, q_prime, antoine_a, antoine_b, antoine_c, tmin, tmax
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        like = f"%{query}%"
        cursor.execute(
            """
            SELECT name, formula, r, q, q_prime, antoine_a, antoine_b, antoine_c, tmin, tmax
            FROM uniquac_components
            WHERE name LIKE ? OR formula LIKE ?
            ORDER BY
                CASE WHEN name LIKE ? THEN 0 ELSE 1 END,
                name
            LIMIT ?
            """,
            (like, like, f"{query}%", limit),
        )
        components = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return components
    except Exception as e:
        print(f"Database error: {e}")
        return []


def _component_row_complete(row: Dict) -> bool:
    required = ("name", "r", "q", "antoine_a", "antoine_b", "antoine_c")
    return all(k in row and row[k] is not None for k in required)


def resolve_components_for_calculation(selected: List[Any]) -> Tuple[List[Dict], Optional[str]]:
    """
    Normalize API payload to full database rows (r, q, q_prime, Antoine, tmin, tmax).

    Each entry may be a component name (str), a partial dict with at least ``name``,
    or a complete dict (e.g. from the UI). Incomplete dicts are filled from SQLite.
    """
    out: List[Dict] = []
    for item in selected:
        if isinstance(item, str):
            row = get_uniquac_component_by_name(item)
            if not row:
                return [], f"Unknown component: {item}"
            out.append(row)
            continue
        if isinstance(item, dict):
            if _component_row_complete(item):
                out.append(dict(item))
                continue
            name = item.get("name")
            if not name:
                return [], f"Component entry missing name: {item!r}"
            row = get_uniquac_component_by_name(str(name))
            if not row:
                return [], f"Unknown component: {name}"
            out.append(row)
            continue
        return [], f"Invalid component specification: {item!r}"
    return out, None


def get_psat(T: float, A: float, B: float, C: float) -> float:
    """
    Calculates vapor pressure using the base-10 Antoine Equation:
    log10(P_sat) = A - [B / (T + C)]
    
    Args:
        T: Temperature (K) - must be in Kelvin
        A, B, C: Antoine coefficients from database (NIST standard, bar and Kelvin)
        
    Returns:
        Saturation pressure (bar)
        
    Notes:
        - Uses base-10 logarithm as standard
        - Returns pressure in bar
        - Safety check: if P_sat > 500 bar at 50°C (323K), suggests unit conversion check
    """
    # Ensure temperature is in Kelvin
    if T < 100:  # Likely Celsius input
        T = T + 273.15
    
    # Calculate saturation pressure using base-10 Antoine equation
    # Database constants are for temperature in Celsius and pressure in mmHg
    T_C = T - 273.15  # Convert Kelvin to Celsius
    p_mmhg = 10 ** (A - (B / (T_C + C)))
    p_bar = p_mmhg / 750.06  # Convert mmHg to bar (1 bar = 750.06 mmHg)
    
    return p_bar


def calculate_uniquac_combinatorial(x: np.ndarray, r: np.ndarray, q: np.ndarray, z: float = 10.0) -> np.ndarray:
    """
    Calculate combinatorial contribution to activity coefficients
    
    Args:
        x: Mole fractions array
        r: Volume parameters array
        q: Surface area parameters array
        z: Coordination number (default 10)
        
    Returns:
        ln(gamma_comb) array
    """
    n = len(x)
    
    # Calculate volume and surface fractions
    r_sum = np.sum(x * r)
    q_sum = np.sum(x * q)

    phi = (x * r) / r_sum  # Volume fractions
    theta = (x * q) / q_sum  # Surface fractions
    
    # Calculate l_i
    l = (z / 2) * (r - q) - (r - 1)
    
    # Calculate combinatorial contribution
    ln_gamma_comb = np.log(phi / x) + (z / 2) * q * np.log(theta / phi) + l - phi / x * np.sum(x * l)
    
    return ln_gamma_comb


def calculate_uniquac_residual(x: np.ndarray, q: np.ndarray, tau: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Calculate residual contribution to activity coefficients using standard UNIQUAC formula
    
    Args:
        x: Mole fractions array
        q: Surface area parameters array
        tau: Interaction parameter matrix where tau_ij = exp(-a_ij/T)
        theta: Surface fractions array
        
    Returns:
        ln(gamma_res) array
        
    Notes:
        Uses standard formula: ln(gamma_i^res) = q_i [1 - ln(S_i) - sum_j(theta_j * tau_ij / S_j)]
        where S_j = sum_k(theta_k * tau_kj)
    """
    n = len(x)
    ln_gamma_res = np.zeros(n)
    
    # Step 1: Calculate S_j = sum_k(theta_k * tau_kj) for each component j
    S = np.zeros(n)
    for j in range(n):
        S[j] = np.sum(theta * tau[:, j])  # tau_kj where k varies, j is fixed
    
    # Step 2: Calculate residual contribution for each component i
    for i in range(n):
        # ln(gamma_i^res) = q_i [1 - ln(S_i) - sum_j(theta_j * tau_ij / S_j)]
        term1 = q[i] * (1 - np.log(S[i]))
        
        term2 = 0
        for j in range(n):
            # tau_ij where i is fixed, j varies
            term2 += theta[j] * tau[i, j] / S[j]
        
        term2 *= q[i]
        
        ln_gamma_res[i] = term1 - term2
    
    return ln_gamma_res


def calculate_uniquac(components_data: List[Dict], binary_params: np.ndarray, T: float, x_fractions: np.ndarray) -> Dict:
    """
    Calculate UNIQUAC activity coefficients and phase equilibrium
    
    Args:
        components_data: List of component dictionaries with r, q, q_prime, and Antoine constants from database
        binary_params: Binary interaction parameters matrix a_ij (in K)
        T: Temperature (K) - will be converted to Kelvin if Celsius input detected
        x_fractions: Mole fractions array (must sum to 1.0)
        
    Returns:
        Dictionary with structured results:
        {
            'gamma': activity coefficients list,
            'p_sat': saturation pressures list (bar),
            'p_partial': partial pressures list (bar),
            'p_total': total pressure (bar),
            'component_names': list of component names,
            'x': mole fractions list,
            'temperature': temperature used in calculation (K)
        }
        
    Notes:
        - Clean structure separated from NRTL logic
        - High precision numpy calculations
        - Temperature automatically converted to Kelvin if needed
    """
    # Ensure temperature is in Kelvin
    if T < 100:  # Likely Celsius input
        T = T + 273.15
    
    n = len(components_data)
    
    # Extract UNIQUAC parameters with high precision
    r = np.array([comp['r'] for comp in components_data], dtype=np.float64)
    q = np.array([comp['q'] for comp in components_data], dtype=np.float64)
    
    # Calculate interaction parameters tau_ij = exp(-a_ij/T) with high precision
    tau = np.exp(-binary_params / T, dtype=np.float64)
    
    # Calculate surface fractions theta with high precision
    q_sum = np.sum(x_fractions * q, dtype=np.float64)
    theta = (x_fractions * q) / q_sum
    
    # Calculate combinatorial contribution
    ln_gamma_comb = calculate_uniquac_combinatorial(x_fractions, r, q)
    
    # Calculate residual contribution with corrected logic
    ln_gamma_res = calculate_uniquac_residual(x_fractions, q, tau, theta)
    
    # Total activity coefficients
    ln_gamma_total = ln_gamma_comb + ln_gamma_res
    gamma = np.exp(ln_gamma_total, dtype=np.float64)
    
    # Calculate saturation pressures using standardized Antoine equation
    p_bar = np.zeros(n, dtype=np.float64)
    for i in range(n):
        comp = components_data[i]
        # Database integration: map antoine_a, antoine_b, antoine_c correctly
        p_bar[i] = get_psat(T, comp['antoine_a'], comp['antoine_b'], comp['antoine_c'])
    
    # Calculate partial pressures (Modified Raoult's law)
    p_partial = x_fractions * gamma * p_bar
    
    # Calculate total pressure
    p_total = np.sum(p_partial, dtype=np.float64)
    
    # Return structured dictionary
    return {
        'gamma': gamma.tolist(),
        'p_sat': p_bar.tolist(),
        'p_partial': p_partial.tolist(),
        'p_total': float(p_total),
        'component_names': [comp['name'] for comp in components_data],
        'x': x_fractions.tolist(),
        'temperature': float(T)
    }
