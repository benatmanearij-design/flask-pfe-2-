"""
UNIFAC Routes Module
Contains all Flask routes for UNIFAC calculator functionality
"""

import numpy as np
from flask import Blueprint, request, jsonify, render_template
from services.unifac_service import (
    calculate_unifac,
    get_unifac_groups,
    get_liquid_unifac_groups,
    get_uniquac_components,
    resolve_unifac_components,
    search_unifac_components,
    calculate_partial_pressures,
)

# Create blueprint
unifac_bp = Blueprint('unifac', __name__)


@unifac_bp.route('/unifac')
def unifac_home():
    """Display UNIFAC model selection page (no pre-loaded components — AJAX search)"""
    return render_template('unifac.html')


@unifac_bp.route('/unifac/components')
def get_components():
    """API endpoint to get available components for UNIFAC"""
    try:
        components = get_uniquac_components()
        return jsonify({'success': True, 'components': components})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@unifac_bp.route('/unifac/search')
def search_components():
    """AJAX endpoint: search components by name/formula (min 2 chars recommended)"""
    q = request.args.get('q', '').strip()
    if len(q) < 2:
        return jsonify({'success': True, 'components': []})
    try:
        results = search_unifac_components(q)
        return jsonify({'success': True, 'components': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@unifac_bp.route('/unifac/groups')
def get_groups():
    """API endpoint to get available UNIFAC functional groups"""
    try:
        groups = get_unifac_groups()
        return jsonify({'success': True, 'groups': groups})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@unifac_bp.route('/unifac/liquid-groups/<liquid_name>')
def get_liquid_groups(liquid_name):
    """API endpoint to get UNIFAC group structure for a specific liquid"""
    try:
        groups = get_liquid_unifac_groups(liquid_name)
        return jsonify({'success': True, 'groups': groups})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@unifac_bp.route('/unifac/calculate', methods=['POST'])
def calculate_unifac_equilibrium():
    """Calculate UNIFAC activity coefficients"""
    try:
        if request.is_json:
            data = request.get_json()
            T = float(data['temperature'])
            selected_components = data['components']
            x_fractions = np.array(data['x_fractions'])
            
            components_data, err = resolve_unifac_components(selected_components)
            if err:
                return jsonify({'success': False, 'error': err})

            # Get gamma overrides if provided
            gamma_overrides = data.get('gamma_overrides', None)

            results = calculate_unifac(components_data, T, x_fractions, gamma_overrides)
            
            return jsonify({'success': True, 'results': results})
            
        else:
            # Handle form data submission
            T = float(request.form['temperature'])
            component_names = request.form.getlist('component_names')
            
            # Get mole fractions
            x_fractions = []
            for i, name in enumerate(component_names):
                x_fractions.append(float(request.form[f'x_{i}']))
            x_fractions = np.array(x_fractions)

            components_data, err = resolve_unifac_components(component_names)
            if err:
                return render_template('unifac.html', error=err)
            
            # Calculate UNIFAC equilibrium
            results = calculate_unifac(components_data, T, x_fractions)
            
            return render_template('unifac.html', results=results, T=T)
            
    except KeyError as e:
        error_msg = f'Missing parameter: {e}'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('unifac.html', error=error_msg)
    except ValueError as e:
        error_msg = 'Invalid parameter value. Please enter valid numbers.'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('unifac.html', error=error_msg)
    except Exception as e:
        error_msg = 'Internal server error during calculation'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('unifac.html', error=error_msg)


@unifac_bp.route('/unifac/plot', methods=['POST'])
def get_unifac_plot():
    """Generate UNIFAC activity coefficient plot"""
    try:
        data = request.get_json()
        component_names = data['component_names']
        current_gamma = np.array(data['gamma'])
        current_x = np.array(data['x'])
        T = float(data['T'])
        
        # Get component data for recalculation across x-range
        components_data, err = resolve_unifac_components(component_names)
        if err:
            return jsonify({'success': False, 'error': err})
        
        # Generate x-range for plotting
        x_range = np.linspace(0.01, 0.99, 20)
        n = len(component_names)
        
        # Calculate for all points in x_range
        gamma_matrix = []
        p_partial_matrix = []
        p_total_list = []
        
        for x_val in x_range:
            if n == 2:
                x_fractions = np.array([x_val, 1 - x_val])
            else:
                x_fractions = np.zeros(n)
                x_fractions[0] = x_val
                remaining = 1 - x_val
                for j in range(1, n):
                    x_fractions[j] = remaining / (n - 1)
            
            # Calculate UNIFAC
            res = calculate_unifac(components_data, T, x_fractions)
            gamma_matrix.append(res['gamma'])
            
            # Use the pressure results attached to unifac results
            if res.get('pressure') and res['pressure']['success']:
                comp_pressures = [c['P_i_bar'] for c in res['pressure']['components']]
                p_partial_matrix.append(comp_pressures)
                p_total_list.append(res['pressure']['P_total_bar'])
            else:
                p_partial_matrix.append([0] * n)
                p_total_list.append(0)
        
        # Convert to arrays and transpose for plotting
        gamma_array = np.array(gamma_matrix).T
        p_partial_array = np.array(p_partial_matrix).T
        p_total_array = np.array(p_total_list)
        
        # Generate plots
        from services.plotting_unifac import generate_unifac_plot, generate_unifac_pressure_plot
        plot_gamma = generate_unifac_plot(component_names, gamma_array, x_range, T)
        plot_pressure = generate_unifac_pressure_plot(component_names, p_partial_array, p_total_array, x_range, T)
        
        return jsonify({
            'success': True, 
            'plot': plot_gamma, 
            'plot_pressure': plot_pressure
        })
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()})


@unifac_bp.route("/unifac/calculate_pressure", methods=["POST"])
def unifac_calculate_pressure():
    """API endpoint to calculate vapor and partial pressures."""
    try:
        data = request.get_json()
        components = data['components']
        mole_fractions = data['mole_fractions']
        gammas = data['gammas']
        temperature_K = data['temperature_K']
        
        pressure_results = calculate_partial_pressures(
            components, 
            mole_fractions, 
            gammas, 
            temperature_K
        )
        
        if pressure_results['success']:
            return jsonify({'success': True, 'pressure': pressure_results})
        else:
            return jsonify({'success': False, 'error': pressure_results.get('error', 'Unknown error')})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
