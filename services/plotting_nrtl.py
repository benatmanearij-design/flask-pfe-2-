"""
Plotting Module for NRTL Activity Coefficient Visualization
Clean, modular plotting functionality separated from main application
"""

import matplotlib
matplotlib.use('Agg')  # Essential for Flask to prevent GUI errors
import matplotlib.pyplot as plt
import numpy as np
import io
import base64


def generate_nrtl_plot(n, names, T, a_matrix, alpha_matrix, antoine_params):
    """
    Generate NRTL activity coefficient plot and return Base64 string
    
    Parameters:
    -----------
    n : int
        Number of components
    names : list
        Component names
    T : float
        Temperature in Kelvin
    a_matrix : numpy array
        NRTL a_ij parameters matrix
    alpha_matrix : numpy array
        NRTL alpha_ij parameters matrix
    antoine_params : list
        Antoine coefficients for each component
    
    Returns:
    --------
    str : Base64 encoded plot string
    """
    
    # Import NRTL function from main app
    from services.nrtl_service import nrtl_multicomponent
    
    # Calculate gamma_i for 100 points of x_1 from 0 to 1
    x_range = np.linspace(0, 1, 100)
    
    # Calculate activity coefficients for each component
    gamma_curves = {}
    
    for comp_idx in range(n):
        gamma_values = []
        for x_point in x_range:
            # Create composition vector for this point
            x_composition = np.zeros(n)
            x_composition[comp_idx] = x_point
            
            # Calculate activity coefficients using NRTL
            gamma = nrtl_multicomponent(x_composition, T, a_matrix, alpha_matrix)
            gamma_values.append(gamma[comp_idx])
        
        gamma_curves[names[comp_idx]] = gamma_values
    
    # Create professional plot
    plt.figure(figsize=(10, 6))
    
    # Plot curves for all components with professional style
    for comp_name, gamma_values in gamma_curves.items():
        plt.plot(x_range, gamma_values, label=comp_name, linewidth=2.5, 
                marker='o', markersize=3, markeredgecolor='white', markeredgewidth=0.5)
    
    # Add grid
    plt.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Add legend with component names
    plt.legend(fontsize=10, framealpha=0.9, loc='best')
    
    # Add dotted line at gamma=1
    plt.axhline(y=1, color='red', linestyle='--', alpha=0.8, linewidth=2, label='Idéalité (y=1)')
    
    # Set labels and title
    plt.xlabel('Fraction molaire, x', fontsize=12, fontweight='500')
    plt.ylabel('Coefficient d\'activité, γ', fontsize=12, fontweight='500')
    plt.title(f'Coefficients d\'Activité NRTL à T = {T:.1f} K', fontsize=14, fontweight='bold', pad=20)
    
    # Professional styling
    plt.xlim(0, 1)
    plt.ylim(0.5, max(max(curve) for curve in gamma_curves.values()) * 1.1)
    
    # Remove top and right spines for cleaner look
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    plt.tight_layout()
    
    # Return plot as Base64 string
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    img_buffer.seek(0)
    plot_base64 = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close()
    
    return plot_base64



   