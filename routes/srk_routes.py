"""Flask routes for Soave-Redlich-Kwong (SRK) equation-of-state calculations."""

from flask import Blueprint, jsonify, render_template, request

from services.plotting_srk import generate_srk_plot
from services.srk_service import SRKService

srk_bp = Blueprint("srk", __name__)


def _kij_from_form(component_count: int):
    """Reconstruct symmetric k_ij matrix from independent pair inputs (i < j)."""
    kij_matrix = [[0.0 for _ in range(component_count)] for _ in range(component_count)]
    for i in range(component_count):
        for j in range(i + 1, component_count):
            value = float(request.form.get(f"kij_{i}_{j}", "0") or 0.0)
            kij_matrix[i][j] = value
            kij_matrix[j][i] = value
    return kij_matrix


@srk_bp.route("/eos/srk", methods=["GET", "POST"])
def eos_srk():
    components = SRKService.get_eos_components()
    result = None
    error = None
    plot_base64 = None

    if request.method == "POST":
        try:
            selected_components = [item.strip() for item in request.form.getlist("components") if item.strip()]
            fractions = [float(item) for item in request.form.getlist("fractions") if item.strip() != ""]
            temperature = float(request.form.get("temperature", "0"))
            pressure = float(request.form.get("pressure", "0"))
            temperature_unit = request.form.get("temperature_unit", "K")
            pressure_unit = request.form.get("pressure_unit", "bar")
            kij_matrix = _kij_from_form(len(selected_components))

            result = SRKService.calculate(
                T=temperature,
                P=pressure,
                compositions=fractions,
                components=selected_components,
                temperature_unit=temperature_unit,
                pressure_unit=pressure_unit,
                kij_matrix=kij_matrix,
            )

            if 2 <= len(selected_components) <= 3:
                plot_base64 = generate_srk_plot(
                    component_names=selected_components,
                    T=temperature,
                    P=pressure,
                    kij_matrix=kij_matrix,
                    temperature_unit=temperature_unit,
                    pressure_unit=pressure_unit,
                )
        except Exception as exc:
            error = str(exc)

    return render_template(
        "srk.html",
        components=components,
        result=result,
        error=error,
        plot_base64=plot_base64,
    )


@srk_bp.route("/eos/srk/calculate", methods=["POST"])
def eos_srk_calculate_api():
    try:
        data = request.get_json(force=True)
        result = SRKService.calculate(
            T=data["temperature"],
            P=data["pressure"],
            compositions=data["fractions"],
            components=data["components"],
            temperature_unit=data.get("temperature_unit", "K"),
            pressure_unit=data.get("pressure_unit", "bar"),
            kij_matrix=data.get("kij_matrix"),
        )
        return jsonify({"success": True, "result": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
