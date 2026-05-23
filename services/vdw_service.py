"""
Van der Waals EOS service for mixture VLE calculations.

Architecture note: this module is self-contained. It fetches critical-property
rows from setup_EDE.py, applies VDW mixing rules with k_ij, solves the cubic
EOS with strict root selection, and returns step-by-step data for the VDW UI.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

R = 8.314  # J/(mol.K)


def _load_ede_critical_properties() -> Dict:
    try:
        from setup_EDE import CRITICAL_PROPERTIES
    except ImportError as exc:
        raise RuntimeError("Unable to import CRITICAL_PROPERTIES from setup_EDE.py") from exc
    return CRITICAL_PROPERTIES


def get_eos_components() -> List[Dict]:
    components = []
    for name, data in _load_ede_critical_properties().items():
        if data.get("Tc_K") is None or data.get("Pc_Pa") is None:
            continue
        components.append({
            "component_name": name,
            "cas": data.get("cas"),
            "Tc_K": data.get("Tc_K"),
            "Pc_Pa": data.get("Pc_Pa"),
            "omega": data.get("omega"),
        })
    return sorted(components, key=lambda item: item["component_name"].lower())


def normalize_temperature(T: float, unit: str = "K") -> float:
    return float(T) + 273.15 if unit == "C" else float(T)


def normalize_pressure(P: float, unit: str = "bar") -> float:
    if unit == "bar":
        return float(P) * 100000.0
    if unit == "kPa":
        return float(P) * 1000.0
    return float(P)


def normalize_kij_matrix(kij_matrix: Optional[List[List[float]]], n: int) -> np.ndarray:
    kij = np.zeros((n, n), dtype=float)
    if kij_matrix is None:
        return kij
    raw = np.asarray(kij_matrix, dtype=float)
    if raw.shape != (n, n):
        raise ValueError("k_ij matrix size must match selected components.")
    if not np.all(np.isfinite(raw)):
        raise ValueError("k_ij matrix contains invalid values.")
    for i in range(n):
        for j in range(n):
            kij[i, j] = 0.0 if i == j else raw[i, j]
    for i in range(n):
        for j in range(i + 1, n):
            value = 0.5 * (kij[i, j] + kij[j, i])
            kij[i, j] = value
            kij[j, i] = value
    return kij


def get_critical_properties(component_names: List[str]) -> Tuple[List[Dict], List[str]]:
    data = _load_ede_critical_properties()
    props = []
    missing = []
    for name in component_names:
        row = data.get(name)
        if not row or row.get("Tc_K") is None or row.get("Pc_Pa") is None:
            missing.append(name)
            continue
        props.append({
            "component_name": name,
            "cas": row.get("cas"),
            "Tc_K": float(row["Tc_K"]),
            "Pc_Pa": float(row["Pc_Pa"]),
            "omega": float(row.get("omega") or 0.0),
        })
    return props, missing


def _normalize_composition(values: np.ndarray) -> np.ndarray:
    if np.any(values < 0):
        raise ValueError("Mole fractions must be non-negative.")
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("Composition sum must be positive.")
    return values / total


def _pure_vdw_parameters(Tc: np.ndarray, Pc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a_i = 27.0 * R**2 * Tc**2 / (64.0 * Pc)
    b_i = R * Tc / (8.0 * Pc)
    return a_i, b_i


def _mixing_rules(z: np.ndarray, a_i: np.ndarray, b_i: np.ndarray, kij: np.ndarray) -> Tuple[float, float, np.ndarray]:
    z = _normalize_composition(z)
    a_ij = np.sqrt(np.outer(a_i, a_i)) * (1.0 - kij)
    a_m = float(np.sum(np.outer(z, z) * a_ij))
    b_m = float(np.sum(z * b_i))
    return a_m, b_m, a_ij


def _volume_roots(T: float, P: float, a_m: float, b_m: float) -> List[float]:
    coeffs = [1.0, -(b_m + R * T / P), a_m / P, -(a_m * b_m / P)]
    roots = []
    minimum = b_m + max(1e-12, abs(b_m) * 1e-8)
    for root in np.roots(coeffs):
        if abs(root.imag) <= 1e-8:
            value = float(root.real)
            if math.isfinite(value) and value > minimum:
                roots.append(value)
    roots.sort()
    if not roots:
        raise ValueError("No physical VDW volume root found with V > b_m.")
    return roots


def _phase_volume(roots: List[float], phase: str) -> float:
    return min(roots) if phase == "liquid" else max(roots)


def _ln_phi(z: np.ndarray, V: float, T: float, P: float, a_i: np.ndarray, b_i: np.ndarray, kij: np.ndarray) -> Tuple[np.ndarray, float, float, np.ndarray]:
    z = _normalize_composition(z)
    a_m, b_m, a_ij = _mixing_rules(z, a_i, b_i, kij)
    if V <= b_m:
        raise ValueError("Invalid fugacity state: V <= b_m.")
    log_arg = P * (V - b_m) / (R * T)
    if log_arg <= 0.0:
        raise ValueError("Invalid fugacity state: logarithm argument <= 0.")
    interaction_sum = np.dot(a_ij, z)
    ln_phi = b_i / (V - b_m) - np.log(log_arg) - (2.0 * interaction_sum) / (R * T * V)
    return ln_phi, a_m, b_m, a_ij


def _phase_calculation(z: np.ndarray, phase: str, T: float, P: float, a_i: np.ndarray, b_i: np.ndarray, kij: np.ndarray) -> Dict:
    z = _normalize_composition(z)
    a_m, b_m, a_ij = _mixing_rules(z, a_i, b_i, kij)
    roots = _volume_roots(T, P, a_m, b_m)
    V = _phase_volume(roots, phase)
    ln_phi, a_m, b_m, a_ij = _ln_phi(z, V, T, P, a_i, b_i, kij)
    phi = np.exp(np.clip(ln_phi, -700.0, 700.0))
    return {
        "composition": z,
        "a_m": a_m,
        "b_m": b_m,
        "a_ij": a_ij,
        "roots": roots,
        "volume": V,
        "ln_phi": ln_phi,
        "phi": phi,
        "Z": P * V / (R * T),
    }


def _wilson_k(T: float, P: float, Tc: np.ndarray, Pc: np.ndarray, omega: np.ndarray) -> np.ndarray:
    ln_k = np.log(Pc / P) + 5.373 * (1.0 + omega) * (1.0 - Tc / T)
    return np.clip(np.exp(np.clip(ln_k, -50.0, 50.0)), 1e-12, 1e12)


def _rachford(beta: float, z: np.ndarray, K: np.ndarray) -> float:
    denom = 1.0 + beta * (K - 1.0)
    if np.any(denom <= 0.0):
        return float("nan")
    return float(np.sum(z * (K - 1.0) / denom))


def _solve_beta(z: np.ndarray, K: np.ndarray) -> Tuple[float, str]:
    f0 = _rachford(0.0, z, K)
    f1 = _rachford(1.0, z, K)
    if not math.isfinite(f0) or not math.isfinite(f1):
        return 0.0, "liquid"
    if f0 <= 0.0 and f1 <= 0.0:
        return 0.0, "liquid"
    if f0 >= 0.0 and f1 >= 0.0:
        return 1.0, "vapor"
    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        fm = _rachford(mid, z, K)
        if abs(fm) <= 1e-13 or hi - lo <= 1e-12:
            return mid, "two_phase"
        if f0 * fm <= 0.0:
            hi = mid
            f1 = fm
        else:
            lo = mid
            f0 = fm
    return 0.5 * (lo + hi), "two_phase"


def _phase_compositions(z: np.ndarray, K: np.ndarray, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    x = z / (1.0 + beta * (K - 1.0))
    x = _normalize_composition(x)
    y = _normalize_composition(K * x)
    return x, y


def _flash_vdw(T: float, P: float, z: np.ndarray, a_i: np.ndarray, b_i: np.ndarray, kij: np.ndarray, Tc: np.ndarray, Pc: np.ndarray, omega: np.ndarray) -> Dict:
    z = _normalize_composition(z)
    K = _wilson_k(T, P, Tc, Pc, omega)
    beta = 0.0
    phase_state = "liquid"
    x = z.copy()
    y = z.copy()
    liquid = None
    vapor = None

    for iteration in range(1, 101):
        beta, phase_state = _solve_beta(z, K)
        x, y = _phase_compositions(z, K, beta)
        liquid = _phase_calculation(x, "liquid", T, P, a_i, b_i, kij)
        vapor = _phase_calculation(y, "vapor", T, P, a_i, b_i, kij)
        K_new = np.clip(liquid["phi"] / vapor["phi"], 1e-12, 1e12)
        error = float(np.max(np.abs(np.log(K_new) - np.log(K))))
        K = K_new
        if error < 1e-7:
            return {"beta": beta, "phase_state": phase_state, "x": x, "y": y, "K": K, "liquid": liquid, "vapor": vapor, "iterations": iteration, "converged": True}

    return {"beta": beta, "phase_state": phase_state, "x": x, "y": y, "K": K, "liquid": liquid, "vapor": vapor, "iterations": 100, "converged": False}


def calcul_vdw(T: float, P: float, compositions: List[float], components: List[str], temperature_unit: str = "K", pressure_unit: str = "bar", kij_matrix: Optional[List[List[float]]] = None) -> Dict:
    selected = [name.strip() for name in components if name and name.strip()]
    if len(selected) < 2:
        raise ValueError("Select at least two components.")
    z = np.asarray(compositions, dtype=float)
    if len(z) != len(selected):
        raise ValueError("Number of fractions must match number of components.")
    if not math.isclose(float(np.sum(z)), 1.0, abs_tol=1e-6):
        raise ValueError("Mole fractions must sum to 1.0.")

    T_K = normalize_temperature(T, temperature_unit)
    P_Pa = normalize_pressure(P, pressure_unit)
    props, missing = get_critical_properties(selected)
    if missing:
        raise ValueError("Missing critical properties for: " + ", ".join(missing))

    Tc = np.asarray([item["Tc_K"] for item in props], dtype=float)
    Pc = np.asarray([item["Pc_Pa"] for item in props], dtype=float)
    omega = np.asarray([item["omega"] for item in props], dtype=float)
    a_i, b_i = _pure_vdw_parameters(Tc, Pc)
    kij = normalize_kij_matrix(kij_matrix, len(selected))
    flash = _flash_vdw(T_K, P_Pa, z, a_i, b_i, kij, Tc, Pc, omega)

    liquid = flash["liquid"]
    vapor = flash["vapor"]
    component_results = []
    total_fugacity_vapor = 0.0
    for idx, name in enumerate(selected):
        f_l = flash["x"][idx] * liquid["phi"][idx] * P_Pa
        f_v = flash["y"][idx] * vapor["phi"][idx] * P_Pa
        total_fugacity_vapor += f_v
        component_results.append({
            "component": name,
            "z_i": float(z[idx]),
            "x_i": float(flash["x"][idx]),
            "y_i": float(flash["y"][idx]),
            "Tc_K": float(Tc[idx]),
            "Pc_Pa": float(Pc[idx]),
            "omega": float(omega[idx]),
            "a_i": float(a_i[idx]),
            "b_i": float(b_i[idx]),
            "phi_L": f"{liquid['phi'][idx]:.6e}",
            "phi_V": f"{vapor['phi'][idx]:.6e}",
            "phi_L_value": float(liquid["phi"][idx]),
            "phi_V_value": float(vapor["phi"][idx]),
            "fugacity_L_Pa": float(f_l),
            "fugacity_V_Pa": float(f_v),
            "fugacity_L_bar": float(f_l / 100000.0),
            "fugacity_V_bar": float(f_v / 100000.0),
            "K_i": float(flash["K"][idx]),
            "status": "Equilibre" if flash["phase_state"] == "two_phase" else flash["phase_state"],
            "equilibrium_note": "At equilibrium: f_i^L = f_i^V" if flash["phase_state"] == "two_phase" else "Boundary single-phase flash result.",
        })

    label = {"two_phase": "Equilibre Liquide-Vapeur", "liquid": "Liquide monophasique", "vapor": "Vapeur monophasique"}[flash["phase_state"]]
    return {
        "T_K": float(T_K),
        "P_Pa": float(P_Pa),
        "P_bar": float(P_Pa / 100000.0),
        "phase_state": label,
        "vapor_fraction": float(flash["beta"]),
        "liquid_fraction": float(1.0 - flash["beta"]),
        "v_liquid": float(liquid["volume"]),
        "v_vapor": float(vapor["volume"]),
        "Z_liquid": float(liquid["Z"]),
        "Z_vapor": float(vapor["Z"]),
        "liquid_roots": [float(v) for v in liquid["roots"]],
        "vapor_roots": [float(v) for v in vapor["roots"]],
        "a_m_liquid": float(liquid["a_m"]),
        "b_m_liquid": float(liquid["b_m"]),
        "a_m_vapor": float(vapor["a_m"]),
        "b_m_vapor": float(vapor["b_m"]),
        "kij_matrix": kij.tolist(),
        "iterations": flash["iterations"],
        "converged": flash["converged"],
        "partial_pressure_total_bar": float(total_fugacity_vapor / 100000.0),
        "equilibrium_points": [{"component": item["component"], "x_i": item["x_i"], "y_i": item["y_i"], "f_L_bar": item["fugacity_L_bar"], "f_V_bar": item["fugacity_V_bar"]} for item in component_results],
        "components": component_results,
    }
