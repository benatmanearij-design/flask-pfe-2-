"""
NRTL Service Module
Contains all NRTL calculation logic and business logic for phase equilibrium calculations
"""

import math
import numpy as np
from .component_service import get_component_by_name


def nrtl_multicomponent(x, T, a_matrix, alpha_matrix):
    """
    Multicomponent NRTL (Non-Random Two-Liquid) model.
    Returns activity coefficients (gamma) for all components.
    
    Parameters:
    x: numpy array of mole fractions (sum = 1)
    T: temperature (K)
    a_matrix: numpy array of interaction parameters a_ij
    alpha_matrix: numpy array of non-randomness parameters alpha_ij
    
    Formula:
    ln(gamma_i) = sum_j(tau_ji * G_ji * x_j) / sum_k(G_ki * x_k) + 
                  sum_j(x_j * G_ij / sum_k(G_kj * x_k) * (tau_ij - sum_m(x_m * tau_mj * G_mj) / sum_k(G_kj * x_k)))
    """
    n = len(x)
    
    # Calculate tau matrix (temperature-dependent)
    tau = a_matrix / T
    
    # Calculate G matrix
    G = np.exp(-alpha_matrix * tau)
    
    # Calculate activity coefficients
    ln_gamma = np.zeros(n)
    
    for i in range(n):
        # First term: sum_j(tau_ji * G_ji * x_j) / sum_k(G_ki * x_k)
        numerator1 = np.sum(tau[:, i] * G[:, i] * x)
        denominator1 = np.sum(G[:, i] * x)
        term1 = numerator1 / denominator1
        
        # Second term: sum_j(x_j * G_ij / sum_k(G_kj * x_k) * (tau_ij - sum_m(x_m * tau_mj * G_mj) / sum_k(G_kj * x_k)))
        term2 = 0
        for j in range(n):
            denominator_j = np.sum(G[:, j] * x)
            inner_sum = np.sum(x * tau[:, j] * G[:, j]) / denominator_j
            term2 += x[j] * G[i, j] / denominator_j * (tau[i, j] - inner_sum)
        
        ln_gamma[i] = term1 + term2
    
    gamma = np.exp(ln_gamma)
    return gamma 


def get_psat(T, A, B, C):
    """
    Calculates vapor pressure using the Antoine Equation:
    log10(P_sat) = A - B / (T + C)
    Returns pressure in bar (converts from mmHg)
    Note: Database Antoine constants are for temperature in Celsius
    """
    # Convert Kelvin to Celsius for Antoine equation
    T_C = T - 273.15
    p_mmhg = 10 ** (A - (B / (T_C + C)))
    return p_mmhg / 750.062  # 1 bar = 750.062 mmHg


def calculate_multicomponent_equilibrium(x, T, a_matrix, alpha_matrix, component_names):
    """
    Calculates phase equilibrium for multicomponent systems using database Antoine constants.
    
    Parameters:
    x: numpy array of mole fractions
    T: temperature (K)
    a_matrix: numpy array of interaction parameters a_ij
    alpha_matrix: numpy array of non-randomness parameters alpha_ij
    component_names: list of component names for database lookup
    
    Returns:
    Dictionary with gamma, p_sat, p_partial, p_total
    """
    n = len(x)
    
    # 1. Get activity coefficients from NRTL
    gamma = nrtl_multicomponent(x, T, a_matrix, alpha_matrix)
    
    # 2. Calculate saturation pressures using Antoine equation from database
    p_sat = np.zeros(n)
    for i, name in enumerate(component_names):
        comp = get_component_by_name(name)
        if comp:
            p_sat[i] = get_psat(T, comp['antoine_a'], comp['antoine_b'], comp['antoine_c'])
        else:
            raise ValueError(f"Component {name} not found in database")
    
    # 3. Calculate partial pressures (Modified Raoult's Law)
    p_partial = x * gamma * p_sat
    
    # 4. Total pressure
    p_total = np.sum(p_partial)
    
    return {
        'gamma': gamma.tolist(),
        'p_sat': p_sat.tolist(),
        'p_partial': p_partial.tolist(),
        'p_total': p_total
    }
