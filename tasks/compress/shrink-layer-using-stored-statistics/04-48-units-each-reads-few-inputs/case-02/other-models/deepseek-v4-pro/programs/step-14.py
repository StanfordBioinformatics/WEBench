# WHY: Check symmetry of M11(h,k) and verify correct symmetric formula.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import quad

def numerical_M11(h, k, rho):
    s = np.sqrt(1 - rho**2)
    def integrand(u):
        cond_mean = rho * u
        alpha = (cond_mean - k) / s
        E_V = cond_mean * norm.cdf(alpha) + s * norm.pdf(alpha)
        return u * norm.pdf(u) * E_V
    res, err = quad(integrand, h, np.inf)
    return res

rho = 0.5
s = np.sqrt(1 - rho**2)
pairs = [(-0.3, 0.2), (0.2, -0.3), (0.5, -0.1), (-0.1, 0.5)]
for h, k in pairs:
    M11_num = numerical_M11(h, k, rho)
    L = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([-h, -k])
    phi_h = norm.pdf(h)
    phi_k = norm.pdf(k)
    M10 = phi_h * norm.cdf((rho*h - k)/s) + rho * phi_k * norm.cdf((rho*k - h)/s)
    M01 = phi_k * norm.cdf((rho*k - h)/s) + rho * phi_h * norm.cdf((rho*h - k)/s)
    # formula that matched earlier:
    M11_asym = rho*L + rho*h*phi_h*norm.cdf((rho*h - k)/s) + rho*k*phi_k*norm.cdf((rho*k - h)/s) + s*phi_k*norm.pdf((h - rho*k)/s)
    print(f"h={h:.3f}, k={k:.3f}: M11_num={M11_num:.8f}, M11_asym={M11_asym:.8f}, diff={M11_num-M11_asym:.6e}")
