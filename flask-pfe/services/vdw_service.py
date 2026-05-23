"""
Van der Waals equation-of-state service for mixtures.

This module is standalone and does not depend on, or modify, the activity
coefficient models NRTL, UNIQUAC, or UNIFAC.
"""

import math
import sqlite3
from typing import Dict, List, Tuple

import numpy as np

from services.db_config import UNIQUAC_DB_PATH


R = 8.314  # J/(mol.K)


def get_eos_components() -> List[Dict]:
    """Return components that have complete critical properties for EOS use."""
    conn = sqlite3.connect(UNIQUAC_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT component_name, cas, Tc_K, Pc_Pa, omega
        FROM ede_critical_properties
        WHERE Tc_K IS NOT NULL AND Pc_Pa IS NOT NULL AND omega IS NOT NULL
        ORDER BY component_name COLLATE NOCASE
        """
    )
    components = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return components


def get_critical_properties(component_names: List[str]) -> Tuple[List[Dict], List[str]]:
    """Fetch Tc, Pc, and omega for selected components."""
    conn = sqlite3.connect(UNIQUAC_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    properties = []
    missing = []
    for name in component_names:
        cursor.execute(
            """
            SELECT component_name, cas, Tc_K, Pc_Pa, omega
            FROM ede_critical_properties
            WHERE component_name = ?
            """,
            (name,),
        )
        row = cursor.fetchone()
        if not row or row["Tc_K"] is None or row["Pc_Pa"] is None or row["omega"] is None:
            missing.append(name)
            continue
        properties.append(dict(row))

    conn.close()
    return properties, missing


def normalize_temperature(T: float, unit: str = "K") -> float:
    """Convert temperature to Kelvin."""
    if unit == "C":
        return T + 273.15
    return T


def normalize_pressure(P: float, unit: str = "bar") -> float:
    """Convert pressure to Pascal."""
    if unit == "bar":
        return P * 100000.0
    if unit == "kPa":
        return P * 1000.0
    return P


def _real_roots(values: np.ndarray, tolerance: float = 1e-8) -> List[float]:
    roots = []
    for value in values:
        if abs(value.imag) <= tolerance:
            root = float(value.real)
            if root > 0:
                roots.append(root)
    return sorted(roots)


def _phase_label(real_roots: List[float], T: float, critical_properties: List[Dict]) -> str:
    if len(real_roots) >= 3:
        return "Equilibre Liquide-Vapeur"
    z_weighted_tc = sum(item["z_i"] * item["Tc_K"] for item in critical_properties)
    if T >= z_weighted_tc:
        return "Fluide monophasique supercritique"
    return "Fluide monophasique"


def calcul_vdw(T: float, P: float, compositions: List[float], components: List[str],
               temperature_unit: str = "K", pressure_unit: str = "bar") -> Dict:
    """
    Calculate mixture VDW properties using the requested mathematical workflow.

    Args:
        T: Temperature entered by the user.
        P: Pressure entered by the user.
        compositions: Global mole fractions z_i.
        components: Component names.
        temperature_unit: K or C.
        pressure_unit: Pa, kPa, or bar.
    """
    if len(components) != len(compositions):
        raise ValueError("The number of components must match the number of mole fractions.")
    if len(components) == 0:
        raise ValueError("At least one component is required.")

    T_K = normalize_temperature(float(T), temperature_unit)
    P_Pa = normalize_pressure(float(P), pressure_unit)
    z = np.asarray(compositions, dtype=float)

    if T_K <= 0:
        raise ValueError("Temperature must be positive.")
    if P_Pa <= 0:
        raise ValueError("Pressure must be positive.")
    if np.any(z < 0):
        raise ValueError("Mole fractions must be non-negative.")

    z_sum = float(np.sum(z))
    if not math.isclose(z_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Mole fractions must sum to 1.0.")

    critical_properties, missing = get_critical_properties(components)
    if missing:
        raise ValueError("Missing critical properties for: " + ", ".join(missing))

    Tc = np.asarray([item["Tc_K"] for item in critical_properties], dtype=float)
    Pc = np.asarray([item["Pc_Pa"] for item in critical_properties], dtype=float)

    # Step 1: pure VDW parameters.
    a_i = (27.0 * R**2 * Tc**2) / (64.0 * Pc)
    b_i = (R * Tc) / (8.0 * Pc)

    # Step 2: classical VDW mixing rules.
    b_m = float(np.sum(z * b_i))
    sqrt_a = np.sqrt(a_i)
    a_m = float(np.sum(np.outer(z, z) * np.sqrt(np.outer(a_i, a_i))))

    # Step 3: cubic molar-volume equation.
    coefficients = [
        1.0,
        -(b_m + (R * T_K / P_Pa)),
        a_m / P_Pa,
        -(a_m * b_m / P_Pa),
    ]
    roots = np.roots(coefficients)
    real_roots = _real_roots(roots)

    if not real_roots:
        raise ValueError("No positive real molar-volume root was found.")

    if len(real_roots) >= 3:
        v_liquid = real_roots[0]
        v_vapor = real_roots[-1]
        phase_state = _phase_label(real_roots, T_K, [])
    else:
        v_single = real_roots[-1]
        v_liquid = None
        v_vapor = v_single
        phase_state = _phase_label(real_roots, T_K, [{"z_i": float(z[i]), **critical_properties[i]} for i in range(len(z))])

    def phi_for_volume(v: float) -> List[float]:
        if v <= b_m:
            raise ValueError("Invalid VDW root: molar volume is smaller than mixture co-volume.")
        log_argument = P_Pa * (v - b_m) / (R * T_K)
        if log_argument <= 0:
            raise ValueError("Invalid logarithm argument in fugacity-coefficient equation.")
        shared_sum = float(np.sum(z * sqrt_a))
        ln_phi = (
            b_i / (v - b_m)
            - np.log(log_argument)
            - (2.0 * sqrt_a * shared_sum) / (R * T_K * v)
        )
        return np.exp(ln_phi).tolist()

    phi_vapor = phi_for_volume(v_vapor)
    phi_liquid = phi_for_volume(v_liquid) if v_liquid is not None else None

    component_results = []
    for idx, name in enumerate(components):
        phi_l = phi_liquid[idx] if phi_liquid is not None else None
        phi_v = phi_vapor[idx]
        k_i = (phi_l / phi_v) if phi_l is not None else None
        if k_i is None:
            status = "Monophasique"
            equilibrium_note = "Une seule phase detectee: le ratio K_i n'est pas defini."
        elif abs(k_i - 1.0) <= 0.05:
            status = "Quasi-equilibre"
            equilibrium_note = "K_i proche de 1: x_i phi_i^L et y_i phi_i^V sont proches."
        elif k_i > 1.0:
            status = "Tendance vapeur"
            equilibrium_note = "phi_i^L > phi_i^V: le composant tend vers la phase vapeur."
        else:
            status = "Tendance liquide"
            equilibrium_note = "phi_i^L < phi_i^V: le composant tend vers la phase liquide."

        component_results.append(
            {
                "component": name,
                "z_i": float(z[idx]),
                "Tc_K": float(Tc[idx]),
                "Pc_Pa": float(Pc[idx]),
                "omega": float(critical_properties[idx]["omega"]),
                "a_i": float(a_i[idx]),
                "b_i": float(b_i[idx]),
                "phi_L": float(phi_l) if phi_l is not None else None,
                "phi_V": float(phi_v),
                "K_i": float(k_i) if k_i is not None else None,
                "status": status,
                "equilibrium_note": equilibrium_note,
            }
        )

    return {
        "T_K": float(T_K),
        "P_Pa": float(P_Pa),
        "P_bar": float(P_Pa / 100000.0),
        "a_m": a_m,
        "b_m": b_m,
        "roots": [float(root) for root in real_roots],
        "v_liquid": float(v_liquid) if v_liquid is not None else None,
        "v_vapor": float(v_vapor),
        "phase_state": phase_state,
        "components": component_results,
    }
