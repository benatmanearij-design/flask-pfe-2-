"""
UNIFAC Service Module
Contains all UNIFAC calculation logic and business logic for phase equilibrium calculations
"""

import math
import numpy as np
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from services.db_config import UNIQUAC_DB_PATH


def get_antoine_constants(liquid_name: str) -> Optional[Dict]:
    """
    Fetch Antoine constants from SQLite database for a specific liquid.
    Includes alias matching for common chemical names.
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Try exact match first
        cursor.execute("SELECT * FROM antoine_constants WHERE liquid_name = ?", (liquid_name,))
        result = cursor.fetchone()
        
        if not result:
            # Try aliases
            aliases = {
                "Hexane": "n-Hexane",
                "Heptane": "n-Heptane",
                "Octane": "n-Octane",
                "n-Butanol": "1-Butanol",
                "Isopropanol": "2-Propanol",
                "Ethyl acetate": "Ethyl Acetate",
                "Acetic acid": "Acetic Acid"
            }
            if liquid_name in aliases:
                cursor.execute("SELECT * FROM antoine_constants WHERE liquid_name = ?", (aliases[liquid_name],))
                result = cursor.fetchone()
        
        conn.close()
        return dict(result) if result else None
    except Exception as e:
        print(f"Database error fetching Antoine constants: {e}")
        return None


def calculate_psat_antoine(liquid_name: str, temperature_K: float) -> Dict:
    """
    Calculate saturation vapor pressure using Antoine equation:
    P_sat_Pa = base ** (A - B / (T_K + C))
    """
    if temperature_K <= 0:
        return {"success": False, "liquid_name": liquid_name, "error": "Temperature must be positive."}
        
    data = get_antoine_constants(liquid_name)
    if not data:
        return {"success": False, "liquid_name": liquid_name, "error": f"No Antoine constants found for {liquid_name}"}
        
    A, B, C = data['A'], data['B'], data['C']
    base = data.get('base', 10.0)
    tmin = data.get('Tmin_K')
    tmax = data.get('Tmax_K')
    
    warning = None
    if tmin is not None and tmax is not None:
        if not (tmin <= temperature_K <= tmax):
            warning = f"Temperature is outside Antoine valid range for {liquid_name}."
            
    try:
        p_sat_pa = base ** (A - B / (temperature_K + C))
        return {
            "success": True,
            "liquid_name": liquid_name,
            "P_sat_Pa": float(p_sat_pa),
            "P_sat_bar": float(p_sat_pa / 100000.0),
            "A": A, "B": B, "C": C, "base": base,
            "Tmin_K": tmin, "Tmax_K": tmax,
            "warning": warning
        }
    except Exception as e:
        return {"success": False, "liquid_name": liquid_name, "error": str(e)}


def calculate_partial_pressures(components: List[str], mole_fractions: List[float], gammas: List[float], temperature_K: float) -> Dict:
    """
    Calculate partial pressures and total pressure using modified Raoult's law:
    P_i = x_i * gamma_i * P_sat_i
    """
    if len(components) != len(mole_fractions) or len(components) != len(gammas):
        return {"success": False, "error": "Inconsistent input lengths."}
        
    if temperature_K <= 0:
        return {"success": False, "error": "Temperature must be positive."}
        
    results = []
    p_total_pa = 0.0
    warnings = []
    
    for i, name in enumerate(components):
        x_i = mole_fractions[i]
        gamma_i = gammas[i]
        
        if not (0 <= x_i <= 1):
            return {"success": False, "error": f"Invalid mole fraction for {name}: {x_i}"}
        if gamma_i <= 0:
            return {"success": False, "error": f"Invalid activity coefficient for {name}: {gamma_i}"}
            
        psat_res = calculate_psat_antoine(name, temperature_K)
        if not psat_res['success']:
            return {"success": False, "error": psat_res['error']}
            
        p_sat_pa = psat_res['P_sat_Pa']
        p_i_pa = x_i * gamma_i * p_sat_pa
        p_total_pa += p_i_pa
        
        if psat_res['warning']:
            warnings.append(psat_res['warning'])
            
        results.append({
            "liquid_name": name,
            "x_i": float(x_i),
            "gamma_i": float(gamma_i),
            "P_sat_Pa": float(p_sat_pa),
            "P_sat_bar": float(p_sat_pa / 100000.0),
            "P_i_Pa": float(p_i_pa),
            "P_i_bar": float(p_i_pa / 100000.0),
            "warning": psat_res['warning']
        })
        
    return {
        "success": True,
        "components": results,
        "P_total_Pa": float(p_total_pa),
        "P_total_bar": float(p_total_pa / 100000.0),
        "warnings": warnings
    }


def get_unifac_groups():
    """
    Fetch all UNIFAC functional groups from SQLite database
    
    Returns:
        List of dictionaries with group data (group_code, group_name, main_group, R_k, Q_k)
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT group_code, group_name, main_group, R_k, Q_k FROM unifac_groups ORDER BY main_group, group_code")
        groups = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return groups
    except Exception as e:
        print(f"Database error: {e}")
        return []


def get_unifac_group_by_code(group_code: str):
    """
    Fetch specific UNIFAC group by code from SQLite database
    
    Args:
        group_code: Group code (e.g., CH3, OH, ACH)
        
    Returns:
        Dictionary with group data or None if not found
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT group_code, group_name, main_group, R_k, Q_k FROM unifac_groups WHERE group_code = ?", (group_code,))
        result = cursor.fetchone()
        
        conn.close()
        return dict(result) if result else None
    except Exception as e:
        print(f"Database error: {e}")
        return None


def get_unifac_interactions():
    """
    Fetch all UNIFAC interaction parameters from SQLite database
    
    Returns:
        List of dictionaries with interaction data (group_m, group_n, a_mn, source)
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT group_m, group_n, a_mn, source FROM unifac_interactions")
        interactions = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return interactions
    except Exception as e:
        print(f"Database error: {e}")
        return []


def get_liquid_unifac_groups(liquid_name: str):
    """
    Fetch UNIFAC group structure for a specific liquid from SQLite database
    
    Args:
        liquid_name: Name of the liquid
        
    Returns:
        List of dictionaries with group_code and frequency_nu_k
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT group_code, frequency_nu_k 
            FROM unifac_liquid_groups 
            WHERE liquid_name = ?
            ORDER BY group_code
        """, (liquid_name,))
        groups = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return groups
    except Exception as e:
        print(f"Database error: {e}")
        return []


def get_uniquac_components():
    """
    Fetch all UNIQUAC components from SQLite database (for liquid selection)
    
    Returns:
        List of dictionaries with component data
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT name, formula FROM uniquac_components ORDER BY name")
        components = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        return components
    except Exception as e:
        print(f"Database error: {e}")
        return []


def search_unifac_components(query: str, limit: int = 20):
    """
    Search UNIFAC-eligible components by name or formula (case-insensitive substring).
    Used by the AJAX search endpoint.

    Args:
        query: Search string (min 2 chars recommended)
        limit: Maximum number of results to return

    Returns:
        List of dicts with keys: name, formula
    """
    try:
        conn = sqlite3.connect(UNIQUAC_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        like = f"%{query}%"
        cursor.execute(
            """
            SELECT DISTINCT name, formula FROM (
                SELECT name, formula FROM uniquac_components
                UNION
                SELECT DISTINCT liquid_name AS name, '' AS formula FROM unifac_liquid_groups
            )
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


def calculate_unifac_combinatorial(x: np.ndarray, r: np.ndarray, q: np.ndarray, z: float = 10.0) -> np.ndarray:
    """
    Calculate combinatorial contribution to activity coefficients (same as UNIQUAC)
    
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


def calculate_unifac_residual(x: np.ndarray, group_data: List[Dict], interaction_params: Dict[str, float], T: float) -> np.ndarray:
    """
    Calculate residual contribution to activity coefficients using UNIFAC formula
    
    Args:
        x: Mole fractions array
        group_data: List of dictionaries with group info for each component
                    Each dict contains: {'groups': {group_code: nu_k}, 'r': r_i, 'q': q_i}
        interaction_params: Dictionary of interaction parameters a_mn
        T: Temperature (K)
        
    Returns:
        ln(gamma_res) array
        
    Notes:
        Uses UNIFAC formula: ln(gamma_i^res) = sum_k nu_k^(i) * [ln(Gamma_k) - ln(Gamma_k^(i))]
        where Gamma_k is the group activity coefficient in the mixture
        and Gamma_k^(i) is the group activity coefficient in pure component i
    """
    n = len(x)
    ln_gamma_res = np.zeros(n)
    
    # Collect all unique groups in the mixture
    all_groups = set()
    for comp_data in group_data:
        all_groups.update(comp_data['groups'].keys())
    all_groups = sorted(list(all_groups))
    
    # Calculate group mole fractions in the mixture
    X_k = np.zeros(len(all_groups))
    total_groups = 0
    for i, comp_data in enumerate(group_data):
        for group_code in all_groups:
            nu_k = comp_data['groups'].get(group_code, 0)
            X_k[all_groups.index(group_code)] += x[i] * nu_k
            total_groups += x[i] * nu_k
    
    # Normalize X_k
    if total_groups > 0:
        X_k = X_k / total_groups
    
    # Calculate group surface fractions theta_k
    Q_k = np.zeros(len(all_groups))
    for group_code in all_groups:
        group_info = get_unifac_group_by_code(group_code)
        if group_info:
            Q_k[all_groups.index(group_code)] = group_info['Q_k']
    
    theta_k = (X_k * Q_k) / np.sum(X_k * Q_k)
    
    # Calculate Psi_mn = exp(-a_mn / T)
    Psi = np.zeros((len(all_groups), len(all_groups)))
    for m_idx, group_m in enumerate(all_groups):
        for n_idx, group_n in enumerate(all_groups):
            a_mn = interaction_params.get(f"{group_m}_{group_n}", 0.0)
            Psi[m_idx, n_idx] = np.exp(-a_mn / T)
    
    # Calculate Gamma_k for the mixture
    Gamma_k = np.zeros(len(all_groups))
    for k_idx, group_k in enumerate(all_groups):
        term1 = Q_k[k_idx] * (1 - np.log(np.sum(theta_k * Psi[:, k_idx])))
        term2 = 0
        for m_idx, group_m in enumerate(all_groups):
            sum_theta_psi = np.sum(theta_k * Psi[:, m_idx])
            term2 += theta_k[m_idx] * Psi[k_idx, m_idx] / sum_theta_psi
        term2 *= Q_k[k_idx]
        Gamma_k[k_idx] = np.exp(term1 - term2)
    
    # Calculate Gamma_k^(i) for each pure component
    Gamma_k_i = np.zeros((n, len(all_groups)))
    for i, comp_data in enumerate(group_data):
        # Calculate group mole fractions in pure component i
        X_k_i = np.zeros(len(all_groups))
        total_groups_i = 0
        for group_code in all_groups:
            nu_k = comp_data['groups'].get(group_code, 0)
            X_k_i[all_groups.index(group_code)] = nu_k
            total_groups_i += nu_k
        
        if total_groups_i > 0:
            X_k_i = X_k_i / total_groups_i
        
        # Calculate group surface fractions in pure component i
        theta_k_i = (X_k_i * Q_k) / np.sum(X_k_i * Q_k)
        
        # Calculate Gamma_k^(i)
        for k_idx, group_k in enumerate(all_groups):
            term1 = Q_k[k_idx] * (1 - np.log(np.sum(theta_k_i * Psi[:, k_idx])))
            term2 = 0
            for m_idx, group_m in enumerate(all_groups):
                sum_theta_psi = np.sum(theta_k_i * Psi[:, m_idx])
                term2 += theta_k_i[m_idx] * Psi[k_idx, m_idx] / sum_theta_psi
            term2 *= Q_k[k_idx]
            Gamma_k_i[i, k_idx] = np.exp(term1 - term2)
    
    # Calculate residual contribution for each component
    for i, comp_data in enumerate(group_data):
        residual_sum = 0
        for group_code in all_groups:
            nu_k = comp_data['groups'].get(group_code, 0)
            if nu_k > 0:
                k_idx = all_groups.index(group_code)
                residual_sum += nu_k * (np.log(Gamma_k[k_idx]) - np.log(Gamma_k_i[i, k_idx]))
        ln_gamma_res[i] = residual_sum
    
    return ln_gamma_res


def calculate_unifac(components_data: List[Dict], T: float, x_fractions: np.ndarray, 
                     gamma_overrides: Optional[Dict] = None) -> Dict:
    """
    Calculate UNIFAC activity coefficients and phase equilibrium
    
    Args:
        components_data: List of component dictionaries with group structures
                        Each dict should contain:
                        - name: component name
                        - groups: dict of {group_code: nu_k}
                        - Optional: gamma_comb_override, gamma_res_override
        T: Temperature (K) - will be converted to Kelvin if Celsius input detected
        x_fractions: Mole fractions array (must sum to 1.0)
        gamma_overrides: Optional dictionary with manual gamma overrides
                        {'gamma_comb': [...], 'gamma_res': [...]}
        
    Returns:
        Dictionary with structured results:
        {
            'gamma': activity coefficients list,
            'gamma_comb': combinatorial contribution list,
            'gamma_res': residual contribution list,
            'component_names': list of component names,
            'x': mole fractions list,
            'temperature': temperature used in calculation (K)
        }
        
    Notes:
        - Uses UNIFAC group contribution method
        - Temperature automatically converted to Kelvin if needed
        - Supports manual overrides for gamma values
    """
    # Ensure temperature is in Kelvin
    if T < 100:  # Likely Celsius input
        T = T + 273.15
    
    n = len(components_data)
    
    # Build group data for each component
    group_data = []
    r = np.zeros(n)
    q = np.zeros(n)
    
    for i, comp in enumerate(components_data):
        groups = comp.get('groups', {})
        
        # Calculate r and q from group contributions
        r_i = 0
        q_i = 0
        for group_code, nu_k in groups.items():
            group_info = get_unifac_group_by_code(group_code)
            if group_info:
                r_i += nu_k * group_info['R_k']
                q_i += nu_k * group_info['Q_k']
        
        r[i] = r_i
        q[i] = q_i
        
        group_data.append({
            'groups': groups,
            'r': r_i,
            'q': q_i
        })
    
    # Get interaction parameters
    interactions = get_unifac_interactions()
    interaction_params = {}
    for inter in interactions:
        key = f"{inter['group_m']}_{inter['group_n']}"
        interaction_params[key] = inter['a_mn']
    
    # Calculate combinatorial contribution
    ln_gamma_comb = calculate_unifac_combinatorial(x_fractions, r, q)
    
    # Calculate residual contribution
    ln_gamma_res = calculate_unifac_residual(x_fractions, group_data, interaction_params, T)
    
    # Apply overrides if provided
    if gamma_overrides:
        if 'gamma_comb' in gamma_overrides and len(gamma_overrides['gamma_comb']) == n:
            ln_gamma_comb = np.array(gamma_overrides['gamma_comb'])
        if 'gamma_res' in gamma_overrides and len(gamma_overrides['gamma_res']) == n:
            ln_gamma_res = np.array(gamma_overrides['gamma_res'])
    
    # Total activity coefficients
    ln_gamma_total = ln_gamma_comb + ln_gamma_res
    gamma = np.exp(ln_gamma_total, dtype=np.float64)
    
    # Calculate pressures
    component_names = [comp['name'] for comp in components_data]
    pressure_results = calculate_partial_pressures(
        component_names, 
        x_fractions.tolist(), 
        gamma.tolist(), 
        float(T)
    )
    
    # Return structured dictionary
    return {
        'gamma': gamma.tolist(),
        'gamma_comb': np.exp(ln_gamma_comb).tolist(),
        'gamma_res': np.exp(ln_gamma_res).tolist(),
        'component_names': component_names,
        'x': x_fractions.tolist(),
        'temperature': float(T),
        'pressure': pressure_results if pressure_results['success'] else None
    }


def resolve_unifac_components(selected: List[Any]) -> Tuple[List[Dict], Optional[str]]:
    """
    Normalize API payload to include UNIFAC group structures.

    Each entry may be a component name (str) or a dict with group information.
    For component names, looks up the group structure from the database.
    """
    out: List[Dict] = []
    for item in selected:
        if isinstance(item, str):
            # Look up group structure from database
            liquid_groups = get_liquid_unifac_groups(item)
            if not liquid_groups:
                return [], f"No UNIFAC group structure found for component: {item}"
            
            groups_dict = {lg['group_code']: lg['frequency_nu_k'] for lg in liquid_groups}
            out.append({
                'name': item,
                'groups': groups_dict
            })
            continue
        if isinstance(item, dict):
            if 'groups' in item:
                # Already has group structure
                out.append(dict(item))
                continue
            name = item.get("name")
            if not name:
                return [], f"Component entry missing name: {item!r}"
            
            # Look up group structure from database
            liquid_groups = get_liquid_unifac_groups(name)
            if not liquid_groups:
                return [], f"No UNIFAC group structure found for component: {name}"
            
            groups_dict = {lg['group_code']: lg['frequency_nu_k'] for lg in liquid_groups}
            out.append({
                'name': name,
                'groups': groups_dict
            })
            continue
        return [], f"Invalid component specification: {item!r}"
    return out, None
