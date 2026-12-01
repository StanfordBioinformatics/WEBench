# WHY: Compute M11(0,0,r) numerically and compare with candidate formula.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad

def M11_numerical(a, b, r):
    def integrand(z2, z1):
        return z1 * z2 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-10, epsrel=1e-10)
    return res

for r in [0.0, 0.5, 0.9, -0.5]:
    m11 = M11_numerical(0.0, 0.0, r)
    print(f"r={r:.3f}: M11(0,0) = {m11:.8f}")
    # Compare with r/4 + sqrt(1-r^2)/(2*pi)
    cand = r/4 + np.sqrt(1 - r**2)/(2*np.pi)
    print(f"  cand = {cand:.8f}")
    # Also with r/4 + sqrt(1-r^2)*phi(0)^2?
    phi0 = norm.pdf(0)
    cand2 = r/4 + np.sqrt(1 - r**2) * phi0 * phi0 / (2*np.pi)
    print(f"  cand2 = {cand2:.8f}")
    # phi(0)^2 = 1/(2pi) = 0.1591549, so sqrt(1-r^2)*phi(0)^2
    cand3 = r/4 + np.sqrt(1 - r**2) * 0.15915494309189535
    print(f"  cand3 = {cand3:.8f}")
