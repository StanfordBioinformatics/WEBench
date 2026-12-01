# WHY: Thoroughly test the M11 formula against numerical integration for many random points.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad

def M11_formula(a, b, r):
    delta = np.sqrt(1 - r**2)
    M00 = multivariate_normal.cdf([a, b], mean=[0,0], cov=[[1, r], [r, 1]])
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi_a_rb = norm.cdf((a - r * b) / delta)
    Phi_b_ra = norm.cdf((b - r * a) / delta)
    phi_a_rb = norm.pdf((a - r * b) / delta)
    term = r * M00 - r * b * phi_b * Phi_a_rb - r * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    return term

def M11_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * z2 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res

# Test many random points
np.random.seed(42)
for _ in range(20):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    r = np.random.uniform(-0.95, 0.95)
    num = M11_numerical(a, b, r)
    form = M11_formula(a, b, r)
    print(f"a={a:7.4f}, b={b:7.4f}, r={r:7.4f}: num={num:15.10f}, form={form:15.10f}, diff={num-form:10.2e}")
