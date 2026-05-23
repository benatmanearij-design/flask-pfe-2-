"""
Flask routes for Van der Waals equation-of-state calculations.
"""

from flask import Blueprint, jsonify, render_template, request

from services.vdw_service import calcul_vdw, get_eos_components


vdw_bp = Blueprint("vdw", __name__)


@vdw_bp.route("/eos/vdw", methods=["GET", "POST"])
def eos_vdw():
    components = get_eos_components()
    result = None
    error = None

    if request.method == "POST":
        try:
            selected_components = [item.strip() for item in request.form.getlist("components") if item.strip()]
            z_values = [float(item) for item in request.form.getlist("fractions") if item.strip() != ""]
            temperature = float(request.form.get("temperature", "0"))
            pressure = float(request.form.get("pressure", "0"))
            temperature_unit = request.form.get("temperature_unit", "K")
            pressure_unit = request.form.get("pressure_unit", "bar")

            result = calcul_vdw(
                T=temperature,
                P=pressure,
                compositions=z_values,
                components=selected_components,
                temperature_unit=temperature_unit,
                pressure_unit=pressure_unit,
            )
        except Exception as exc:
            error = str(exc)

    return render_template("VDW.html", components=components, result=result, error=error)


@vdw_bp.route("/eos/vdw/calculate", methods=["POST"])
def eos_vdw_calculate_api():
    try:
        data = request.get_json(force=True)
        result = calcul_vdw(
            T=data["temperature"],
            P=data["pressure"],
            compositions=data["fractions"],
            components=data["components"],
            temperature_unit=data.get("temperature_unit", "K"),
            pressure_unit=data.get("pressure_unit", "bar"),
        )
        return jsonify({"success": True, "result": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
