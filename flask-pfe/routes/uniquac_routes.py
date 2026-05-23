"""
UNIQUAC Routes Module
Contains all Flask routes for UNIQUAC calculator functionality
"""

import numpy as np
from flask import Blueprint, request, jsonify, render_template
from services.uniquac_service import (
    calculate_uniquac,
    get_uniquac_components,
    resolve_components_for_calculation,
    search_uniquac_components,
)
from services.plotting_uniquac import generate_uniquac_plot

# Create blueprint
uniquac_bp = Blueprint('uniquac', __name__)


@uniquac_bp.route('/uniquac')
def uniquac():
    """Display UNIQUAC model selection page (no pre-loaded components — AJAX search)"""
    return render_template('uniquac.html')


@uniquac_bp.route('/uniquac/components')
def get_components():
    """API endpoint to get available UNIQUAC components"""
    try:
        components = get_uniquac_components()
        return jsonify({'success': True, 'components': components})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@uniquac_bp.route('/uniquac/search')
def search_components():
    """AJAX endpoint: search components by name/formula (min 2 chars recommended)"""
    q = request.args.get('q', '').strip()
    if len(q) < 2:
        return jsonify({'success': True, 'components': []})
    try:
        results = search_uniquac_components(q)
        return jsonify({'success': True, 'components': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@uniquac_bp.route('/uniquac/plot', methods=['POST'])
def get_uniquac_plot():
    """Generate UNIQUAC activity coefficient plot"""
    try:
        data = request.get_json()
        component_names = data['component_names']
        current_gamma = np.array(data['gamma'])
        current_x = np.array(data['x'])
        current_p_sat = np.array(data['p_sat']) if 'p_sat' in data else None
        current_p_partial = np.array(data['p_partial']) if 'p_partial' in data else None
        T = float(data['T'])
        
        # Get component data for recalculation across x-range
        from services.uniquac_service import get_uniquac_components
        components = get_uniquac_components()
        
        # Find selected components by name
        selected_components_data = []
        for name in component_names:
            for comp in components:
                if comp['name'] == name:
                    selected_components_data.append(comp)
                    break
        
        if len(selected_components_data) != len(component_names):
            return jsonify({'success': False, 'error': 'Could not find all components in database'})
        
        # Generate x-range for plotting
        x_range = np.linspace(0.01, 0.99, 20)
        n = len(component_names)
        
        # Get binary params from request if available
        binary_params = np.zeros((n, n))
        if 'binary_params' in data:
            binary_params = np.array(data['binary_params'])
        
        # Calculate gamma across x-range
        gamma_matrix = []
        p_sat_matrix = []
        p_partial_matrix = []
        
        for x_val in x_range:
            # For binary systems: x1 = x_val, x2 = 1 - x_val
            if n == 2:
                x_fractions = np.array([x_val, 1 - x_val])
            else:
                # For multicomponent systems, use equal distribution for remaining components
                x_fractions = np.zeros(n)
                x_fractions[0] = x_val
                remaining = 1 - x_val
                for j in range(1, n):
                    x_fractions[j] = remaining / (n - 1)
            
            # Calculate for this composition
            from services.uniquac_service import calculate_uniquac
            results = calculate_uniquac(selected_components_data, binary_params, T, x_fractions)
            
            # Handle edge cases: when x is very close to 0 or 1, gamma should be 1.0 for pure component
            gamma = np.array(results['gamma'])
            for i in range(n):
                if x_fractions[i] > 0.999:  # Pure component
                    gamma[i] = 1.0
                elif x_fractions[i] < 0.001:  # Infinite dilution - keep calculated value
                    pass  # Keep the calculated gamma at infinite dilution
            
            gamma_matrix.append(gamma.tolist())
            p_sat_matrix.append(results['p_sat'])
            p_partial_matrix.append(results['p_partial'])
        
        # Convert to arrays
        gamma_array = np.array(gamma_matrix).T  # Transpose to get (n_components, n_points)
        p_sat_array = np.array(p_sat_matrix).T
        p_partial_array = np.array(p_partial_matrix).T
        
        # Generate plot
        plot_base64 = generate_uniquac_plot(component_names, gamma_array, x_range, T, p_sat_array, p_partial_array)
        
        return jsonify({'success': True, 'plot': plot_base64})
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()})


@uniquac_bp.route('/uniquac/calculate', methods=['POST'])
def calculate_uniquac_equilibrium():
    """Calculate UNIQUAC phase equilibrium"""
    try:
        if request.is_json:
            data = request.get_json()
            T = float(data['temperature'])
            selected_components = data['components']
            x_fractions = np.array(data['x_fractions'])
            
            components_data, err = resolve_components_for_calculation(selected_components)
            if err:
                return jsonify({'success': False, 'error': err})

            n = len(components_data)
            binary_params = np.zeros((n, n))

            if 'binary_params' in data:
                binary_params = np.array(data['binary_params'])

            results = calculate_uniquac(components_data, binary_params, T, x_fractions)
            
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

            components_data, err = resolve_components_for_calculation(component_names)
            if err:
                return render_template('uniquac.html', error=err)
            
            # Build binary parameters matrix
            n = len(component_names)
            binary_params = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        param_key = f'a_{i}_{j}'
                        if param_key in request.form:
                            binary_params[i, j] = float(request.form[param_key])
            
            # Calculate UNIQUAC equilibrium
            results = calculate_uniquac(components_data, binary_params, T, x_fractions)
            
            return render_template('uniquac.html', results=results, T=T)
            
    except KeyError as e:
        error_msg = f'Missing parameter: {e}'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('uniquac.html', error=error_msg)
    except ValueError as e:
        error_msg = 'Invalid parameter value. Please enter valid numbers.'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('uniquac.html', error=error_msg)
    except Exception as e:
        error_msg = 'Internal server error during calculation'
        if request.is_json:
            return jsonify({'success': False, 'error': error_msg})
        else:
            return render_template('uniquac.html', error=error_msg)
