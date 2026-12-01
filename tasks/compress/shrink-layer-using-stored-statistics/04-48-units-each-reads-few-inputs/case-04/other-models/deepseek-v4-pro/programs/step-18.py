# WHY: Test symmetry of M11 formula.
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

a, b, r = 1.0, -0.5, 0.3
print("M11_formula(a,b):", M11_formula(a, b, r))
print("M11_formula(b,a):", M11_formula(b, a, r))
print("M11_numerical(a,b):", M11_numerical(a, b, r))
print("M11_numerical(b,a):", M11_numerical(b, a, r))
# Also check with a=b
a2, b2, r2 = 0.5, 0.5, 0.9
print("a=b=0.5, r=0.9:")
print(" formula(a,b):", M11_formula(a2, b2, r2))
print(" formula(b,a):", M11_formula(b2, a2, r2))
print(" numerical(a,b):", M11_numerical(a2, b2, r2))
