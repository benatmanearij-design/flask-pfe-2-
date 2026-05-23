"""
UNIFAC plotting helpers.

The UI consumes these functions as base64 PNG data URLs generated with
matplotlib. This avoids the previous Plotly JSON/browser rendering path.
"""

from io import BytesIO
import base64

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _figure_to_data_url(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _style_axes(ax):
    ax.grid(True, color="#e2e8f0", linewidth=0.8)
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#cbd5e0")


def generate_unifac_plot(component_names, gamma, x, T):
    """
    Generate UNIFAC activity coefficient plot with matplotlib.

    Args:
        component_names: list of component names.
        gamma: activity coefficients array shaped n_components x n_points.
        x: mole fraction grid.
        T: temperature in K.

    Returns:
        PNG data URL string.
    """
    gamma = np.asarray(gamma, dtype=float)
    x = np.asarray(x, dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for i, name in enumerate(component_names):
        ax.plot(
            x,
            gamma[i],
            marker="o",
            markersize=3.5,
            linewidth=2.0,
            color=COLORS[i % len(COLORS)],
            label=name,
        )

    ax.axhline(1.0, linestyle="--", color="#718096", linewidth=1.2, label="Ideal (gamma=1)")
    ax.set_title(f"UNIFAC Activity Coefficients at {T:.1f} K", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mole fraction x")
    ax.set_ylabel("Activity coefficient gamma")
    _style_axes(ax)
    ax.legend(loc="best", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return _figure_to_data_url(fig)


def generate_unifac_pressure_plot(component_names, partial_pressures, total_pressures, x, T):
    """
    Generate UNIFAC pressure plot with matplotlib.

    Args:
        component_names: list of component names.
        partial_pressures: n_components x n_points array in bar.
        total_pressures: n_points array in bar.
        x: mole fraction grid.
        T: temperature in K.

    Returns:
        PNG data URL string.
    """
    partial_pressures = np.asarray(partial_pressures, dtype=float)
    total_pressures = np.asarray(total_pressures, dtype=float)
    x = np.asarray(x, dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for i, name in enumerate(component_names):
        ax.plot(
            x,
            partial_pressures[i],
            linewidth=2.0,
            color=COLORS[i % len(COLORS)],
            label=f"P {name}",
        )

    ax.plot(x, total_pressures, color="#111827", linewidth=2.6, linestyle="--", label="P total")
    ax.set_title(f"Pressure vs mole fraction at {T:.1f} K", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mole fraction x")
    ax.set_ylabel("Pressure (bar)")
    _style_axes(ax)
    ax.legend(loc="best", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return _figure_to_data_url(fig)
