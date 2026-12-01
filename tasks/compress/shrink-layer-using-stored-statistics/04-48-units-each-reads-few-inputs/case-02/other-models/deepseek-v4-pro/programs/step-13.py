# WHY: Test the newly derived M11 formula.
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

def M11_formula_new(h, k, rho):
    s = np.sqrt(1 - rho**2)
    L = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([-h, -k])
    phi_h = norm.pdf(h)
    phi_k = norm.pdf(k)
    term1 = rho * L
    term2 = rho * h * phi_h * norm.cdf((rho*h - k)/s)
    term3 = rho * k * phi_k * norm.cdf((rho*k - h)/s)
    term4 = s * phi_k * norm.pdf((h - rho*k)/s)  # note pdf is symmetric
    return term1 + term2 + term3 + term4

# Test cases
test_cases = [
    (0.3, -0.2, 0.5),
    (-0.3, -0.2, 0.5),
    (0.3, -0.2, -0.5),
    (0.3, -0.2, 0.9),
    (0.3, -0.2, 0.0),
    (0.0, 0.0, 0.5),
]
for a, b, rho in test_cases:
    h = -a
    k = -b
    M11_num = numerical_M11(h, k, rho)
    M11_new = M11_formula_new(h, k, rho)
    print(f"a={a:.3f}, b={b:.3f}, rho={rho:.3f}: M11_num={M11_num:.8f}, M11_new={M11_new:.8f}, diff={M11_num - M11_new:.6e}")
