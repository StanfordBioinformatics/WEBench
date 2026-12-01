# WHY: Compute M11 precisely for a test case to help derive formula.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad

def M11_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * z2 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       a, np.inf, lambda x: b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res

print("M11(1, -0.5, 0.3) =", M11_numerical(1, -0.5, 0.3))
# Also compute M00, M10, M01
def M00_numerical(a, b, r):
    return multivariate_normal.cdf([a, b], mean=[0,0], cov=[[1, r], [r, 1]])

def M10_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       a, np.inf, lambda x: b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res

print("M00:", M00_numerical(1, -0.5, 0.3))
print("M10:", M10_numerical(1, -0.5, 0.3))
print("M01:", M10_numerical(-0.5, 1, 0.3))  # M01(a,b,r) = M10(b,a,r)
