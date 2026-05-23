"""PR plotting service: liquid/vapor fugacity curves versus mole fraction."""

import base64
import html
from typing import List, Optional, Tuple

import numpy as np

from services import pr_service as pr

try:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def _feed_composition(x_first: float, n: int) -> np.ndarray:
    z = np.zeros(n, dtype=float)
    z[0] = float(x_first)
    if n == 2:
        z[1] = 1.0 - z[0]
    else:
        z[1:] = (1.0 - z[0]) / (n - 1)
    return z


def _is_monophasic_phase_state(phase_state: str) -> bool:
    lowered = (phase_state or "").lower()
    return "monophasique" in lowered or lowered in {"liquid", "vapor"}


def _single_phase_fugacities_bar(
    z: np.ndarray,
    component_names: List[str],
    T_K: float,
    P_Pa: float,
    kij_matrix: Optional[List[List[float]]],
) -> List[Tuple[float, float, float]]:
    """Fugacities at feed composition z using liquid and vapor PR roots (bar)."""
    selected = [name.strip() for name in component_names if name and name.strip()]
    props, missing = pr.get_critical_properties(selected)
    if missing:
        raise ValueError("Missing critical properties for: " + ", ".join(missing))

    z = pr._normalize_composition(np.asarray(z, dtype=float))
    Tc = np.asarray([item["Tc_K"] for item in props], dtype=float)
    Pc = np.asarray([item["Pc_Pa"] for item in props], dtype=float)
    omega = np.asarray([item["omega"] for item in props], dtype=float)
    a_i, b_i = pr._pure_pr_parameters(T_K, Tc, Pc, omega)
    kij = pr.normalize_kij_matrix(kij_matrix, len(selected))

    liquid = pr._phase_calculation(z, "liquid", T_K, P_Pa, a_i, b_i, kij)
    vapor = pr._phase_calculation(z, "vapor", T_K, P_Pa, a_i, b_i, kij)

    rows = []
    for idx in range(len(selected)):
        f_l = float(z[idx] * liquid["phi"][idx] * P_Pa / 100000.0)
        f_v = float(z[idx] * vapor["phi"][idx] * P_Pa / 100000.0)
        rows.append((float(z[idx]), f_l, f_v))
    return rows


def _flash_fugacities_bar(
    z: np.ndarray,
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]],
    temperature_unit: str,
    pressure_unit: str,
) -> List[Tuple[float, float, float]]:
    """Equilibrium fugacities from the PR flash (two-phase region)."""
    result = pr.calcul_pr(
        T=T,
        P=P,
        compositions=z.tolist(),
        components=component_names,
        temperature_unit=temperature_unit,
        pressure_unit=pressure_unit,
        kij_matrix=kij_matrix,
    )
    rows = []
    for item in result["components"]:
        rows.append(
            (
                float(item["x_i"]),
                float(item["fugacity_L_bar"]),
                float(item["fugacity_V_bar"]),
            )
        )
    return rows


def _pr_fugacity_rows(
    z: np.ndarray,
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]],
    temperature_unit: str,
    pressure_unit: str,
) -> List[Tuple[float, float, float]]:
    """
    Return (x_i, f_i^L, f_i^V) in bar for each component.

    Monophasic (V/F = 0 or 1): single-phase fugacity at feed z on both branches.
    Two-phase: equilibrium flash fugacities.
    """
    try:
        result = pr.calcul_pr(
            T=T,
            P=P,
            compositions=z.tolist(),
            components=component_names,
            temperature_unit=temperature_unit,
            pressure_unit=pressure_unit,
            kij_matrix=kij_matrix,
        )
        if _is_monophasic_phase_state(result.get("phase_state", "")):
            T_K = float(result["T_K"])
            P_Pa = float(result["P_Pa"])
            return _single_phase_fugacities_bar(z, component_names, T_K, P_Pa, kij_matrix)
        return [
            (float(item["x_i"]), float(item["fugacity_L_bar"]), float(item["fugacity_V_bar"]))
            for item in result["components"]
        ]
    except Exception:
        T_K = pr.normalize_temperature(T, temperature_unit)
        P_Pa = pr.normalize_pressure(P, pressure_unit)
        return _single_phase_fugacities_bar(z, component_names, T_K, P_Pa, kij_matrix)


def generate_pr_plot(
    component_names: List[str],
    T: float,
    P: float,
    kij_matrix: Optional[List[List[float]]] = None,
    temperature_unit: str = "K",
    pressure_unit: str = "bar",
    points: int = 60,
) -> str:
    """Plot f_i^L (dashed) and f_i^V (solid) versus mole fraction for each component."""
    n = len(component_names)
    if n < 2:
        raise ValueError("At least two components are required for a PR plot.")

    grid = np.linspace(0.0, 1.0, max(5, int(points)))
    component_x = [[] for _ in range(n)]
    component_f_l = [[] for _ in range(n)]
    component_f_v = [[] for _ in range(n)]

    for x_first in grid:
        z = _feed_composition(x_first, n)
        try:
            rows = _pr_fugacity_rows(
                z,
                component_names,
                T,
                P,
                kij_matrix,
                temperature_unit,
                pressure_unit,
            )
            for idx, (x_i, f_l, f_v) in enumerate(rows):
                component_x[idx].append(x_i)
                component_f_l[idx].append(f_l)
                component_f_v[idx].append(f_v)
        except Exception:
            for idx in range(n):
                component_x[idx].append(float(z[idx]))
                component_f_l[idx].append(np.nan)
                component_f_v[idx].append(np.nan)

    if plt is None:
        return _svg_plot_base64(component_names, component_x, component_f_l, component_f_v)
    return _matplotlib_plot_base64(component_names, component_x, component_f_l, component_f_v)


def _matplotlib_plot_base64(component_names, component_x, component_f_l, component_f_v) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(component_names)))
    for idx, name in enumerate(component_names):
        color = colors[idx]
        ax.plot(
            component_x[idx],
            component_f_v[idx],
            linewidth=2.2,
            linestyle="-",
            color=color,
            label=f"{name}: f_i^V",
        )
        ax.plot(
            component_x[idx],
            component_f_l[idx],
            linewidth=2.0,
            linestyle="--",
            color=color,
            label=f"{name}: f_i^L",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mole fraction x_i")
    ax.set_ylabel("Component fugacity (bar)")
    ax.set_title("PR fugacity evolution — liquid (dashed) and vapor (solid)")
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


def _svg_plot_base64(component_names, component_x, component_f_l, component_f_v) -> str:
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 45, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    all_y = [
        y
        for series in (component_f_l + component_f_v)
        for y in series
        if np.isfinite(y)
    ]
    y_max = max(all_y) if all_y else 1.0
    y_max = y_max * 1.08 if y_max > 0 else 1.0
    colors = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#7c3aed", "#0891b2"]

    def sx(x):
        return left + max(0.0, min(1.0, float(x))) * plot_w

    def sy(y):
        return top + plot_h - (max(0.0, float(y)) / y_max) * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(
        f'<text x="{width/2}" y="25" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700">'
        "PR fugacity — liquid (dashed) / vapor (solid)</text>"
    )
    parts.append(f'<text x="{width/2}" y="500" text-anchor="middle" font-family="Arial" font-size="14">Mole fraction x_i</text>')
    parts.append(
        f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" '
        'font-family="Arial" font-size="14">Fugacity (bar)</text>'
    )

    for tick in range(6):
        x = left + tick * plot_w / 5
        value = tick / 5
        parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top + plot_h}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{x}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{value:.1f}</text>')
        y = top + plot_h - tick * plot_h / 5
        yval = y_max * tick / 5
        parts.append(f'<line x1="{left}" y1="{y}" x2="{left + plot_w}" y2="{y}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11">{yval:.2g}</text>')

    for idx, name in enumerate(component_names):
        color = colors[idx % len(colors)]
        pts_v = []
        pts_l = []
        for x, f_v in zip(component_x[idx], component_f_v[idx]):
            if np.isfinite(x) and np.isfinite(f_v):
                pts_v.append(f"{sx(x):.2f},{sy(f_v):.2f}")
        for x, f_l in zip(component_x[idx], component_f_l[idx]):
            if np.isfinite(x) and np.isfinite(f_l):
                pts_l.append(f"{sx(x):.2f},{sy(f_l):.2f}")
        parts.append(_svg_polyline(pts_v, color, dashed=False))
        parts.append(_svg_polyline(pts_l, color, dashed=True))
        legend_y = top + 18 + idx * 34
        parts.append(f'<line x1="{left + plot_w - 210}" y1="{legend_y}" x2="{left + plot_w - 175}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left + plot_w - 168}" y="{legend_y + 4}" font-family="Arial" font-size="11">{html.escape(name)} f^V</text>')
        parts.append(
            f'<line x1="{left + plot_w - 210}" y1="{legend_y + 16}" x2="{left + plot_w - 175}" y2="{legend_y + 16}" '
            f'stroke="{color}" stroke-width="2.5" stroke-dasharray="7,5"/>'
        )
        parts.append(f'<text x="{left + plot_w - 168}" y="{legend_y + 20}" font-family="Arial" font-size="11">{html.escape(name)} f^L</text>')

    parts.append("</svg>")
    return base64.b64encode("".join(parts).encode("utf-8")).decode("ascii")
