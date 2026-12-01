# WHY: Test J_x = E[x I(x>a, y>b)] via numerical integration (quad) and compare candidate formulas.
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.stats import multivariate_normal

def J_x_numerical(a, b, rho):
    s = np.sqrt(1 - rho**2)
    # integrand: x * phi(x) * Phi( (rho x - b)/s )
    def integrand(x):
        return x * norm.pdf(x) * norm.cdf( (rho * x - b) / s )
    # integrate from a to infinity (use large upper bound)
    res, err = quad(integrand, a, np.inf)
    return res

def J_x_candidate1(a, b, rho):
    # formula with rho not divided by s
    s = np.sqrt(1 - rho**2)
    term1 = norm.pdf(a) * norm.cdf( (rho * a - b) / s )
    term2 = rho * norm.pdf(b) * norm.cdf( (rho * b - a) / s )
    return term1 + term2

def J_x_candidate2(a, b, rho):
    # derived formula with rho/s
    s = np.sqrt(1 - rho**2)
    term1 = norm.pdf(a) * norm.cdf( (rho * a - b) / s )
    term2 = (rho / s) * norm.pdf(b) * norm.cdf( (rho * b - a) / s )
    return term1 + term2

# Test random params
np.random.seed(42)
for _ in range(5):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    rho = np.random.uniform(-0.9, 0.9)
    num = J_x_numerical(a, b, rho)
    c1 = J_x_candidate1(a, b, rho)
    c2 = J_x_candidate2(a, b, rho)
    print(f"a={a:.4f}, b={b:.4f}, rho={rho:.4f}: num={num:.8f}, c1={c1:.8f}, c2={c2:.8f}")
