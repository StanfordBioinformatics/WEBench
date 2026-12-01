# WHY: Test the formula for M10 (E[ U I(U > -a, V > -b) ]) against numerical integration.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad

def M10_numerical(a, b, rho):
    # Compute E[ U I(U > -a, V > -b) ] by numerical integration
    # U, V standard bivariate normal with correlation rho
    # We need to integrate u * phi_2(u,v) over u > -a, v > -b
    # Use dblquad
    def integrand(v, u):
        return u * multivariate_normal.pdf([u, v], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # limits: u from -a to inf, v from -b to inf
    # dblquad expects inner integral first? We'll do u outer, v inner.
    res, err = dblquad(lambda v, u: u * multivariate_normal.pdf([u, v], mean=[0,0], cov=[[1, rho], [rho, 1]]),
                       -a, np.inf, lambda u: -b, lambda u: np.inf, epsabs=1e-6, epsrel=1e-6)
    return res

def M10_formula(a, b, rho):
    # Formula: M10 = phi(a) * Phi( (b - rho*a)/sqrt(1-rho^2) ) + rho * phi(b) * Phi( (a - rho*b)/sqrt(1-rho^2) )
    if rho == 1.0 or rho == -1.0:
        # handle separately
        return None
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi1 = norm.cdf((b - rho * a) / np.sqrt(1 - rho**2))
    Phi2 = norm.cdf((a - rho * b) / np.sqrt(1 - rho**2))
    return phi_a * Phi1 + rho * phi_b * Phi2

# Test a few values
test_cases = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (1.0, -0.5, 0.3), (-1.0, 2.0, -0.5)]
for a, b, rho in test_cases:
    num = M10_numerical(a, b, rho)
    form = M10_formula(a, b, rho)
    print(f"a={a:.3f}, b={b:.3f}, rho={rho:.3f}: numerical={num:.6f}, formula={form:.6f}, diff={num-form:.6e}")
