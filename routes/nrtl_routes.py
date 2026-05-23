"""
NRTL Routes Module
Contains all Flask routes for NRTL calculator functionality
"""

import numpy as np
from flask import Blueprint, request, jsonify, render_template, redirect, url_for
from services.nrtl_service import calculate_multicomponent_equilibrium

# Create blueprint
nrtl_bp = Blueprint('nrtl', __name__)




@nrtl_bp.route('/calcul', methods=['GET', 'POST'])
def calcul():
    if request.method == 'POST':
        try:
            # Check if request is JSON (from JavaScript) or form data (from traditional form)
            if request.is_json:
                data = request.get_json()
                num_components = int(data['num_components'])
                T = float(data['temperature'])
                
                # Get component names and mole fractions
                component_names = data['component_names']
                x = np.array(data['x'])
                
                # Build interaction matrices
                a_matrix = np.array(data['a_matrix'])
                alpha_matrix = np.array(data['alpha_matrix'])
            else:
                # Traditional form data handling
                num_components = int(request.form['num_components'])
                T = float(request.form['temperature'])
                
                # Get component names and mole fractions
                component_names = []
                x = []
                
                for i in range(num_components):
                    component_names.append(request.form[f'component_name_{i}'])
                    x.append(float(request.form[f'x_{i}']))
                
                # Convert to numpy array
                x = np.array(x)
                
                # Build interaction matrices
                a_matrix = np.zeros((num_components, num_components))
                alpha_matrix = np.zeros((num_components, num_components))
                
                for i in range(num_components):
                    for j in range(num_components):
                        a_matrix[i, j] = float(request.form[f'a_{i}_{j}'])
                        alpha_matrix[i, j] = float(request.form[f'alpha_{i}_{j}'])
            
            # Calculate multicomponent equilibrium
            results = calculate_multicomponent_equilibrium(x, T, a_matrix, alpha_matrix, component_names)
            
            # Add component names to results
            results['component_names'] = component_names
            results['x'] = x.tolist()
            
            # Return JSON response for JavaScript or render template for traditional form
            if request.is_json:
                return jsonify(results)
            else:
                return render_template('calcul.html', results=results)
        
        except KeyError as e:
            if request.is_json:
                return jsonify({'error': f'Missing parameter: {e}'})
            else:
                return render_template('calcul.html', error=f'Missing parameter: {e}')
        except ValueError as e:
            if request.is_json:
                return jsonify({'error': 'Invalid parameter value. Please enter valid numbers.'})
            else:
                return render_template('calcul.html', error='Invalid parameter value. Please enter valid numbers.')
        except Exception as e:
            if request.is_json:
                return jsonify({'error': 'Internal server error during calculation'})
            else:
                return render_template('calcul.html', error='Internal server error during calculation')
    
    # GET request - just display the form
    return render_template('calcul.html')


@nrtl_bp.route('/get_graph', methods=['POST'])
def get_graph():
    """Neutralized route - client-side plotting now used"""
    return jsonify({"status": "use_client_side"})


@nrtl_bp.route('/calculate', methods=['GET', 'POST'])
def calculate():
    if request.method == 'POST':
        try:
            # Get form data
            x1 = float(request.form['x1'])
            T = float(request.form['T'])
            a12 = float(request.form['a12'])
            a21 = float(request.form['a21'])
            alpha = float(request.form['alpha'])
            
            # Get component names from form (for database lookup)
            component1_name = request.form.get('component1_name', 'Component 1')
            component2_name = request.form.get('component2_name', 'Component 2')
            component_names = [component1_name, component2_name]
            
            # Calculate Phase Equilibrium using binary function for backward compatibility
            x = np.array([x1, 1.0 - x1])
            a_matrix = np.array([[0, a12], [a21, 0]])
            alpha_matrix = np.array([[0, alpha], [alpha, 0]])
            
            results = calculate_multicomponent_equilibrium(x, T, a_matrix, alpha_matrix, component_names)
            
            # Convert to binary format for template compatibility
            binary_results = {
                'gamma_1': results['gamma'][0],
                'gamma_2': results['gamma'][1],
                'p_sat_1': results['p_sat'][0],
                'p_sat_2': results['p_sat'][1],
                'p_1': results['p_partial'][0],
                'p_2': results['p_partial'][1],
                'p_total': results['p_total']
            }
            
            # Render template with results
            return render_template('index.html', 
                                 results=binary_results,
                                 input_data={
                                     'x1': x1, 'T': T,
                                     'a12': a12, 'a21': a21, 'alpha': alpha,
                                     'component1_name': component1_name,
                                     'component2_name': component2_name
                                 })
        
        except KeyError as e:
            return render_template('index.html', error=f'Missing parameter: {e}')
        except ValueError as e:
            return render_template('index.html', error='Invalid parameter value. Please enter valid numbers.')
        except Exception as e:
            return render_template('index.html', error='Internal server error during calculation')
    
    # GET request - just display the form
    return render_template('index.html')
