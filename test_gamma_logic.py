import sys
sys.path.append('.')
import numpy as np
from services.uniquac_service import get_uniquac_components, calculate_uniquac

print('Testing corrected UNIQUAC plotting logic...')

components = get_uniquac_components()
if len(components) >= 2:
    test_components = components[:2]
    components_data = [
        {
            'name': comp['name'],
            'r': comp['r'],
            'q': comp['q'],
            'q_prime': comp['q_prime'],
            'antoine_a': comp['antoine_a'],
            'antoine_b': comp['antoine_b'],
            'antoine_c': comp['antoine_c']
        }
        for comp in test_components
    ]
    
    binary_params = np.array([[0, 100], [50, 0]], dtype=np.float64)
    T = 298.15
    
    # Test at x1 = 1 (pure component 1)
    x_fractions = np.array([1.0, 0.0], dtype=np.float64)
    results = calculate_uniquac(components_data, binary_params, T, x_fractions)
    gamma1 = results['gamma'][0]
    gamma2 = results['gamma'][1]
    print(f'At x1=1.0 (pure component 1): gamma1={gamma1:.4f}, gamma2={gamma2:.4f}')
    print('  Expected: gamma1 ~ 1.0, gamma2 at max (infinite dilution)')
    
    # Test at x1 = 0 (pure component 2)
    x_fractions = np.array([0.0, 1.0], dtype=np.float64)
    results = calculate_uniquac(components_data, binary_params, T, x_fractions)
    gamma1 = results['gamma'][0]
    gamma2 = results['gamma'][1]
    print(f'At x1=0.0 (pure component 2): gamma1={gamma1:.4f}, gamma2={gamma2:.4f}')
    print('  Expected: gamma1 at max (infinite dilution), gamma2 ~ 1.0')
    
    # Test at x1 = 0.5
    x_fractions = np.array([0.5, 0.5], dtype=np.float64)
    results = calculate_uniquac(components_data, binary_params, T, x_fractions)
    gamma1 = results['gamma'][0]
    gamma2 = results['gamma'][1]
    print(f'At x1=0.5 (mixture): gamma1={gamma1:.4f}, gamma2={gamma2:.4f}')
    
    # Test pressure calculation
    print(f'Partial pressures: P1={results["p_partial"][0]:.4f}, P2={results["p_partial"][1]:.4f}')
    print(f'Expected: P1 = x1 * gamma1 * P_sat1, P2 = x2 * gamma2 * P_sat2')
    print(f'Verification: {results["p_partial"][0]:.4f} ~ {0.5 * gamma1 * results["p_sat"][0]:.4f}')
    
    print('\n[OK] Gamma values should be close to 1.0 at pure component points')
    print('[OK] If gamma is > 1.0 at x=1.0, there is a calculation error')
else:
    print('ERROR: Not enough components')
