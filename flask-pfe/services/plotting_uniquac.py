"""
UNIQUAC Plotting Module
Contains plotting functions for UNIQUAC activity coefficients and phase equilibrium
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import io
import base64


def generate_uniquac_plot(component_names, gamma, x, T, p_sat=None, p_partial=None):
    """
    Generate UNIQUAC activity coefficient plot for multicomponent systems
    
    Args:
        component_names: List of component names
        gamma: Activity coefficients array (n_components x n_points)
        x: Mole fractions array (n_points)
        T: Temperature (K)
        p_sat: Optional saturation pressures array (bar)
        p_partial: Optional partial pressures array (bar)
    
    Returns:
        Base64 encoded PNG string of the plot
    """
    # Create figure with subplots
    if p_sat is not None and p_partial is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    
    # Plot activity coefficients for all components
    n_components = len(component_names)
    colors = plt.cm.tab10(np.linspace(0, 1, n_components))
    
    for i, name in enumerate(component_names):
        ax1.plot(x, gamma[i], 'o-', color=colors[i], linewidth=2, 
                markersize=6, label=name, alpha=0.8)
    
    ax1.axhline(y=1, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax1.set_xlabel('Mole Fraction', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Activity Coefficient (γ)', fontsize=12, fontweight='bold')
    ax1.set_title(f'UNIQUAC Activity Coefficients at {T:.1f} K', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9, ncol=2 if n_components > 5 else 1)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # Customize spines
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_linewidth(1.2)
    ax1.spines['bottom'].set_linewidth(1.2)
    
    # Plot partial pressures if available
    if p_sat is not None and p_partial is not None:
        for i, name in enumerate(component_names):
            ax2.plot(x, p_partial[i], 'o-', color=colors[i], linewidth=2,
                    markersize=6, label=f'{name} (partial)', alpha=0.8)
            # Plot saturation pressure as horizontal line (constant at given T)
            if p_sat.ndim == 1:
                ax2.axhline(y=p_sat[i], color=colors[i], linestyle='--', 
                           linewidth=1.5, alpha=0.6, label=f'{name} (saturation)')
            else:
                ax2.plot(x, p_sat[i], '--', color=colors[i], linewidth=1.5,
                        alpha=0.6, label=f'{name} (saturation)')
        
        # Plot total pressure
        p_total = np.sum(p_partial, axis=0)
        ax2.plot(x, p_total, 'k-', linewidth=2.5, label='Total Pressure', alpha=0.9)
        
        ax2.set_xlabel('Mole Fraction', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Pressure (bar)', fontsize=12, fontweight='bold')
        ax2.set_title('Partial and Total Pressures', fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=8, ncol=2 if n_components > 5 else 1)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(bottom=0)
        
        # Customize spines
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_linewidth(1.2)
        ax2.spines['bottom'].set_linewidth(1.2)
    
    plt.tight_layout()
    
    # Return plot as Base64 string
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    img_buffer.seek(0)
    plot_base64 = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close()
    
    return plot_base64





def generate_uniquac_composition_plot(component_names, gamma_values, x_values, T):
    """
    Generate simple UNIQUAC composition plot
    
    Args:
        component_names: List of component names
        gamma_values: Dictionary of gamma values for each composition
        x_values: List of mole fraction arrays
        T: Temperature (K)
    
    Returns:
        Base64 encoded PNG string of the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(component_names)))
    
    for i, name in enumerate(component_names):
        if i < len(x_values):
            ax.plot(x_values[i], gamma_values[i], 'o-', color=colors[i], 
                   linewidth=2, markersize=6, label=name)
    
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.set_xlabel('Mole Fraction', fontsize=12, fontweight='bold')
    ax.set_ylabel('Activity Coefficient (γ)', fontsize=12, fontweight='bold')
    ax.set_title(f'UNIQUAC Activity Coefficients at {T:.1f} K', 
                  fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    
    # Customize spines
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
