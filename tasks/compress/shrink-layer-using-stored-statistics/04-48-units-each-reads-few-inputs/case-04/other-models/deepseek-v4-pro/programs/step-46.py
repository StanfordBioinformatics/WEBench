# WHY: Numerically verify the derivative of G w.r.t rho: dG/drho = M00.
import numpy as np
from scipy.stats import norm, multivariate_normal

def G_func(a, b, rho):
    if abs(rho) >= 1.0:
        rho = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    cov = [[1, rho], [rho, 1]]
    M00 = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov)
    delta = np.sqrt(1 - rho**2)
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi_a_rb = norm.cdf((a - rho * b) / delta)
    Phi_b_ra = norm.cdf((b - rho * a) / delta)
    M10 = phi_a * Phi_b_ra + rho * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho * phi_a * Phi_b_ra
    phi_a_rb = norm.pdf((a - rho * b) / delta)
    M11 = rho * M00 - rho * b * phi_b * Phi_a_rb - rho * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + b * M10 + a * M01 + a * b * M00
    return G, M00

# Test a few points
test_points = [(0.5, -0.3, 0.6), (1.0, -0.5, 0.3), (0.0, 0.0, 0.0), (-1.0, 2.0, -0.5)]
for a, b, rho in test_points:
    G1, M00_1 = G_func(a, b, rho)
    eps = 1e-6
    G2, _ = G_func(a, b, rho + eps)
    dG_num = (G2 - G1) / eps
    print(f"a={a:.4f}, b={b:.4f}, rho={rho:.4f}: dG_num={dG_num:.8f}, M00={M00_1:.8f}, diff={dG_num - M00_1:.2e}")
