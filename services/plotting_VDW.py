"""VDW plotting service: pressure/fugacity evolution for every component."""

import base64
import html
from typing import List, Optional

import numpy as np

from services.vdw_service import calcul_vdw

try:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def generate_vdw_plot(component_names: List[str], T: float, P: float, kij_matrix: Optional[List[List[float]]] = None, temperature_unit: str = "K", pressure_unit: str = "bar", points: int = 60) -> str:
    """Plot fugacity/pressure evolution of each component versus its own mole fraction."""
    n = len(component_names)
    if n < 2:
        raise ValueError("At least two components are required for a VDW plot.")

    grid = np.linspace(0.001, 0.999, max(5, int(points)))
    component_x = [[] for _ in range(n)]
    component_pressure = [[] for _ in range(n)]

    for x_first in grid:
        z = np.zeros(n, dtype=float)
        z[0] = float(x_first)
        if n == 2:
            z[1] = 1.0 - z[0]
        else:
            z[1:] = (1.0 - z[0]) / (n - 1)

        try:
            result = calcul_vdw(T=T, P=P, compositions=z.tolist(), components=component_names, temperature_unit=temperature_unit, pressure_unit=pressure_unit, kij_matrix=kij_matrix)
            for idx, item in enumerate(result["components"]):
                component_x[idx].append(item["x_i"])
                component_pressure[idx].append(item["fugacity_V_bar"])
        except Exception:
            for idx in range(n):
                component_x[idx].append(np.nan)
                component_pressure[idx].append(np.nan)

    if plt is None:
        return _svg_plot_base64(component_names, component_x, component_pressure)
    return _matplotlib_plot_base64(component_names, component_x, component_pressure)


def _matplotlib_plot_base64(component_names, component_x, component_pressure) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(component_names)))
    for idx, name in enumerate(component_names):
        ax.plot(component_x[idx], component_pressure[idx], linewidth=2.2, color=colors[idx], label=f"{name}: f_i^V vs x_i")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Liquid mole fraction x_i")
    ax.set_ylabel("Component fugacity / pressure contribution (bar)")
    ax.set_title("VDW pressure evolution for each component")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def _svg_plot_base64(component_names, component_x, component_pressure) -> str:
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 45, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    all_y = [y for series in component_pressure for y in series if np.isfinite(y)]
    y_max = max(all_y) if all_y else 1.0
    y_max = y_max * 1.08 if y_max > 0 else 1.0
    colors = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#7c3aed", "#0891b2"]

    def sx(x): return left + max(0.0, min(1.0, float(x))) * plot_w
    def sy(y): return top + plot_h - (max(0.0, float(y)) / y_max) * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827"/>')
    parts.append(f'<text x="{width/2}" y="25" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700">VDW pressure evolution for each component</text>')
    parts.append(f'<text x="{width/2}" y="500" text-anchor="middle" font-family="Arial" font-size="14">Liquid mole fraction x_i</text>')
    parts.append(f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="Arial" font-size="14">f_i vapor (bar)</text>')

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
        points = []
        for x, y in zip(component_x[idx], component_pressure[idx]):
            if np.isfinite(x) and np.isfinite(y):
                points.append(f'{sx(x):.2f},{sy(y):.2f}')
        if points:
            color = colors[idx % len(colors)]
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(points)}"/>')
            legend_y = top + 20 + idx * 20
            parts.append(f'<line x1="{left + plot_w - 180}" y1="{legend_y}" x2="{left + plot_w - 145}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
            parts.append(f'<text x="{left + plot_w - 138}" y="{legend_y + 4}" font-family="Arial" font-size="12">{html.escape(name)}</text>')
    parts.append('</svg>')
    return base64.b64encode("".join(parts).encode("utf-8")).decode("ascii")
