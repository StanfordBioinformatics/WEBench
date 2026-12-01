# WHY: Test analytical formulas for E_relu_relu and its derivative w.r.t rho, and the special cases.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import quad

# standard normal PDF and CDF
phi = norm.pdf
Phi = norm.cdf

def E_relu_relu_generic(alpha, beta, rho):
    """Compute E[max(0,U+alpha) max(0,V+beta)] for standard bivariate normal with corr rho."""
    if abs(rho) > 1 - 1e-12:
        return _E_relu_relu_rho_eq_1(alpha, beta, rho) if rho > 0 else _E_relu_relu_rho_eq_minus1(alpha, beta)
    s = np.sqrt(1 - rho**2)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([alpha, beta])
    phi_a = phi(alpha)
    phi_b = phi(beta)
    A = (beta - rho * alpha) / s
    B = (alpha - rho * beta) / s
    Phi_A = Phi(A)
    Phi_B = Phi(B)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * phi(B)  # note phi(B) = phi(-B) = phi((alpha - rho beta)/s)
    return term1 + term2 + term3 + term4

def _E_relu_relu_rho_eq_1(alpha, beta, rho_sign=1):
    # rho = 1
    gamma = min(alpha, beta)
    delta = max(alpha, beta)
    # E = Phi(gamma)*(1 + gamma*delta) + phi(gamma)*delta
    return Phi(gamma) * (1 + gamma * delta) + phi(gamma) * delta

def _E_relu_relu_rho_eq_minus1(alpha, beta):
    # rho = -1, U = -V
    a = -alpha  # lower bound for U
    b = beta   # upper bound for U
    if b <= a:
        # no overlap
        return 0.0
    # E = int_{a}^{b} (U+alpha)(beta-U) phi(U) dU
    # = -E[U^2] + (beta - alpha) E[U] + alpha beta E[1]
    # using truncated moments formulas
    Phi_a = Phi(a)
    Phi_b = Phi(b)
    phi_a = phi(a)
    phi_b = phi(b)
    E1 = Phi_b - Phi_a
    EU = phi_a - phi_b
    EU2 = a * phi_a - b * phi_b + Phi_b - Phi_a
    # product = -U^2 + (beta - alpha)U + alpha beta
    E = -EU2 + (beta - alpha) * EU + alpha * beta * E1
    return E

# Test generic vs MC
np.random.seed(42)
n = 200000
for alpha, beta, rho in [(0.3, -0.2, 0.5), (0.3, -0.2, -0.5), (0.0, 0.0, 0.0), (1.0, -1.0, 0.9), (0.5, 0.2, -0.9), (0.3, -0.2, 0.9999)]:
    Z = np.random.randn(n, 2)
    Z[:,1] = rho * Z[:,0] + np.sqrt(1 - rho**2) * Z[:,1]
    U = Z[:,0]; V = Z[:,1]
    mc = np.mean(np.maximum(U + alpha, 0) * np.maximum(V + beta, 0))
    an = E_relu_relu_generic(alpha, beta, rho)
    print(f"alpha={alpha:.3f}, beta={beta:.3f}, rho={rho:.4f}: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")

# Test rho=1 case
alpha, beta = 0.3, -0.2
# rho=1 MC
n = 200000
U = np.random.randn(n)
V = U  # rho=1
mc = np.mean(np.maximum(U + alpha, 0) * np.maximum(V + beta, 0))
an = E_relu_relu_generic(alpha, beta, 1.0)
print(f"rho=1: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")

# rho=-1 case
alpha, beta = 0.3, -0.2
U = np.random.randn(n)
V = -U
mc = np.mean(np.maximum(U + alpha, 0) * np.maximum(V + beta, 0))
an = E_relu_relu_generic(alpha, beta, -1.0)
print(f"rho=-1: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")
