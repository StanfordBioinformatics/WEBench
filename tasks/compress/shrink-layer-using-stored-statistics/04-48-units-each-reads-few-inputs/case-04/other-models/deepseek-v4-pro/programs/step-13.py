# WHY: Compute M11(a,b,r) numerically for a test case to help derive the formula.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad

def M11_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * z2 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    # integrate over z1 > -a, z2 > -b
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res

def M00_numerical(a, b, r):
    return multivariate_normal.cdf([a, b], mean=[0,0], cov=[[1, r], [r, 1]])

a, b, r = 1.0, -0.5, 0.3
M11 = M11_numerical(a, b, r)
M00 = M00_numerical(a, b, r)
print("M11 =", M11)
print("M00 =", M00)
print("r*M00 =", r*M00)
print("sqrt(1-r^2)*phi(a)*phi(b) =", np.sqrt(1-r**2)*norm.pdf(a)*norm.pdf(b))
print("M11 - r*M00 =", M11 - r*M00)
# Also compute M10
def M10_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res
M10 = M10_numerical(a, b, r)
M01 = M10_numerical(b, a, r)
print("M10 =", M10)
print("M01 =", M01)
# Reconstruct G
G = M11 + b*M10 + a*M01 + a*b*M00
print("G from components =", G)
# Compare with direct G
def G_numerical(a,b,r):
    def integrand(z2, z1):
        return (z1+a)*(z2+b) * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res
print("Direct G =", G_numerical(a,b,r))
