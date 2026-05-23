"""SRK plotting service: fugacity coefficient phi_i vs liquid mole fraction x_1."""

import base64
import html
from typing import List, Optional, Tuple

import numpy as np

from services import srk_service as srk

try:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def _feed_composition(x_first: float, n: int) -> np.ndarray:
    """Build global feed z from x_1 (component 1 mole fraction)."""
    x1 = float(np.clip(x_first, 0.0, 1.0))
    z = np.zeros(n, dtype=float)
    z[0] = x1
    if n == 2:
        z[1] = 1.0 - x1
    else:
        remainder = 1.0 - x1
        z[1:] = remainder / (n - 1) if remainder > 0.0 else 0.0
    return z


def _is_monophasic_phase_state(phase_state: str) -> bool:
    lowered = (phase_state or "").lower()
    return "monophasique" in lowered or lowered in {"liquid", "vapor"}


def _single_phase_phi_at_z(
    z: np.ndarray,
    component_names: List[str],
    T_K: float,
    P_Pa: float,
    kij_matrix: Optional[List[List[float]]],
) -> Tuple[float, List[Tuple[float, float]]]:
    """phi_i^L and phi_i^V at feed z; abscissa is always x_1 = z[0]."""
    selected = [name.strip() for name in component_names if name and name.strip()]
    props, missing = srk.get_critical_properties(selected)
    if missing:
        raise ValueError("Missing critical properties for: " + ", ".join(missing))

    z = srk._normalize_composition(np.asarray(z, dtype=float))
    Tc = np.asarray([item["Tc_K"] for item in props], dtype=float)
    Pc = np.asarray([item["Pc_Pa"] for item in props], dtype=float)
    omega = np.asarray([item["omega"] for item in props], dtype=float)
    a_i, b_i = srk._pure_srk_parameters(T_K, Tc, Pc, omega)
    kij = srk.normalize_kij_matrix(kij_matrix, len(selected))

    liquid = srk._phase_calculation(z, "liquid", T_K, P_Pa, a_i, b_i, kij)
    vapor = srk._phase_calculation(z, "vapor", T_K, P_Pa, a_i, b_i, kij)

    values = [
        (float(liquid["phi"][idx]), float(vapor["phi"][idx]))
        for idx in range(len(selected))
    ]
    return float(z[0]), values


def _equilibrium_phi_at_z(
    z: np.ndarray,
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]],
    temperature_unit: str,
    pressure_unit: str,
) -> Tuple[float, List[Tuple[float, float]]]:
    """Flash SRK; abscissa x_1 is always liquid mole fraction of component 1."""
    result = srk.calcul_srk(
        T=T,
        P=P,
        compositions=z.tolist(),
        components=component_names,
        temperature_unit=temperature_unit,
        pressure_unit=pressure_unit,
        kij_matrix=kij_matrix,
    )
    x_1 = float(result["components"][0]["x_i"])
    values = [
        (float(item["phi_L_value"]), float(item["phi_V_value"]))
        for item in result["components"]
    ]
    return x_1, values


def _srk_profile_point(
    z: np.ndarray,
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]],
    temperature_unit: str,
    pressure_unit: str,
) -> Tuple[float, List[Tuple[float, float]]]:
    """
    One plot point: (x_1, [(phi_L, phi_V) per component]).

    Monophasic (V/F = 0 or 1): single-phase SRK roots at feed z.
    Two-phase: equilibrium flash; all curves share x_1 from the liquid phase.
    """
    try:
        result = srk.calcul_srk(
            T=T,
            P=P,
            compositions=z.tolist(),
            components=component_names,
            temperature_unit=temperature_unit,
            pressure_unit=pressure_unit,
            kij_matrix=kij_matrix,
        )
        if _is_monophasic_phase_state(result.get("phase_state", "")):
            return _single_phase_phi_at_z(
                z,
                component_names,
                float(result["T_K"]),
                float(result["P_Pa"]),
                kij_matrix,
            )
        return _equilibrium_phi_at_z(
            z, component_names, T, P, kij_matrix, temperature_unit, pressure_unit
        )
    except Exception:
        T_K = srk.normalize_temperature(T, temperature_unit)
        P_Pa = srk.normalize_pressure(P, pressure_unit)
        return _single_phase_phi_at_z(z, component_names, T_K, P_Pa, kij_matrix)


def generate_srk_plot(
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]] = None,
    temperature_unit: str = "K",
    pressure_unit: str = "bar",
    points: int = 60,
) -> str:
    """
    Plot phi_i^L (dashed) and phi_i^V (solid) versus x_1 for binary/ternary mixtures.
    Curves are continuous across monophasic and two-phase regions.
    """
    n = len(component_names)
    if n < 2 or n > 3:
        raise ValueError("SRK plot is available for binary or ternary mixtures only.")

    grid = np.linspace(0.0, 1.0, max(5, int(points)))
    x_curve: List[float] = []
    component_phi_l = [[] for _ in range(n)]
    component_phi_v = [[] for _ in range(n)]

    for x_first in grid:
        z = _feed_composition(x_first, n)
        try:
            x_1, phi_rows = _srk_profile_point(
                z,
                component_names,
                T,
                P,
                kij_matrix,
                temperature_unit,
                pressure_unit,
            )
            x_curve.append(x_1)
            for idx, (phi_l, phi_v) in enumerate(phi_rows):
                component_phi_l[idx].append(phi_l)
                component_phi_v[idx].append(phi_v)
        except Exception:
            x_curve.append(float(z[0]))
            for idx in range(n):
                component_phi_l[idx].append(np.nan)
                component_phi_v[idx].append(np.nan)

    order = np.argsort(x_curve)
    x_sorted = [x_curve[i] for i in order]
    phi_l_sorted = [[component_phi_l[j][i] for i in order] for j in range(n)]
    phi_v_sorted = [[component_phi_v[j][i] for i in order] for j in range(n)]

    if plt is None:
        return _svg_plot_base64(component_names, x_sorted, phi_l_sorted, phi_v_sorted)
    return _matplotlib_plot_base64(component_names, x_sorted, phi_l_sorted, phi_v_sorted)


def _matplotlib_plot_base64(component_names, x_curve, component_phi_l, component_phi_v) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(component_names)))
    for idx, name in enumerate(component_names):
        color = colors[idx]
        ax.plot(
            x_curve,
            component_phi_v[idx],
            linewidth=2.2,
            linestyle="-",
            color=color,
            label=f"{name}: phi_i^V",
        )
        ax.plot(
            x_curve,
            component_phi_l[idx],
            linewidth=2.0,
            linestyle="--",
            color=color,
            label=f"{name}: phi_i^L",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Liquid mole fraction x_1")
    ax.set_ylabel("Fugacity coefficient phi_i")
    ax.set_title("SRK fugacity coefficient vs x_1 — liquid (dashed) / vapor (solid)")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def _svg_polyline(points: List[str], color: str, dashed: bool) -> str:
    if not points:
        return ""
    dash = ' stroke-dasharray="7,5"' if dashed else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{" ".join(points)}"/>'


def _svg_plot_base64(component_names, x_curve, component_phi_l, component_phi_v) -> str:
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 45, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    all_y = [
        y
        for series in (component_phi_l + component_phi_v)
        for y in series
        if np.isfinite(y)
    ]
    y_max = max(all_y) if all_y else 1.0
    y_min = min(all_y) if all_y else 0.0
    span = max(y_max - y_min, 1e-9)
    y_max = y_max + 0.08 * span
    y_min = max(0.0, y_min - 0.08 * span)
    colors = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#7c3aed", "#0891b2"]

    def sx(x):
        return left + max(0.0, min(1.0, float(x))) * plot_w

    def sy(y):
        return top + plot_h - ((float(y) - y_min) / (y_max - y_min)) * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(
        f'<text x="{width/2}" y="25" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700">'
        "SRK phi_i vs x_1 — liquid (dashed) / vapor (solid)</text>"
    )
    parts.append(f'<text x="{width/2}" y="500" text-anchor="middle" font-family="Arial" font-size="14">x_1</text>')
    parts.append(
        f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" '
        'font-family="Arial" font-size="14">phi_i</text>'
    )

    for tick in range(6):
        x = left + tick * plot_w / 5
        value = tick / 5
        parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top + plot_h}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{x}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{value:.1f}</text>')
        y = top + plot_h - tick * plot_h / 5
        yval = y_min + (y_max - y_min) * tick / 5
        parts.append(f'<line x1="{left}" y1="{y}" x2="{left + plot_w}" y2="{y}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11">{yval:.3g}</text>')

    for idx, name in enumerate(component_names):
        color = colors[idx % len(colors)]
        pts_v = []
        pts_l = []
        for x, phi_v in zip(x_curve, component_phi_v[idx]):
            if np.isfinite(x) and np.isfinite(phi_v):
                pts_v.append(f"{sx(x):.2f},{sy(phi_v):.2f}")
        for x, phi_l in zip(x_curve, component_phi_l[idx]):
            if np.isfinite(x) and np.isfinite(phi_l):
                pts_l.append(f"{sx(x):.2f},{sy(phi_l):.2f}")
        parts.append(_svg_polyline(pts_v, color, dashed=False))
        parts.append(_svg_polyline(pts_l, color, dashed=True))
        legend_y = top + 18 + idx * 34
        parts.append(f'<line x1="{left + plot_w - 210}" y1="{legend_y}" x2="{left + plot_w - 175}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left + plot_w - 168}" y="{legend_y + 4}" font-family="Arial" font-size="11">{html.escape(name)} phi^V</text>')
        parts.append(
            f'<line x1="{left + plot_w - 210}" y1="{legend_y + 16}" x2="{left + plot_w - 175}" y2="{legend_y + 16}" '
            f'stroke="{color}" stroke-width="2.5" stroke-dasharray="7,5"/>'
        )
        parts.append(f'<text x="{left + plot_w - 168}" y="{legend_y + 20}" font-family="Arial" font-size="11">{html.escape(name)} phi^L</text>')

    parts.append("</svg>")
    return base64.b64encode("".join(parts).encode("utf-8")).decode("ascii")
