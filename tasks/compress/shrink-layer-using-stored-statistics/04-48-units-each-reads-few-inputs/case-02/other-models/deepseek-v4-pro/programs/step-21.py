# WHY: Test the derivative identity d/drho E[relu(U+alpha) relu(V+beta)] = Phi2(alpha, beta; rho).
import numpy as np
from scipy.stats import norm, multivariate_normal

def E_relu_relu(alpha, beta, rho):
    if abs(rho) > 1 - 1e-12:
        rho_clip = np.sign(rho) * (1 - 1e-12)
    else:
        rho_clip = rho
    L = multivariate_normal.cdf([alpha, beta], mean=[0.,0.], cov=[[1., rho_clip], [rho_clip, 1.]])
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    s = np.sqrt(1 - rho_clip**2)
    A = (beta - rho_clip * alpha) / s
    B = (alpha - rho_clip * beta) / s
    Phi_A = norm.cdf(A)
    Phi_B = norm.cdf(B)
    term1 = L * (rho_clip + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * norm.pdf(B)
    return term1 + term2 + term3 + term4

# Test derivative
alpha = 0.3
beta = -0.2
rho = 0.5
eps = 1e-6
E_plus = E_relu_relu(alpha, beta, rho + eps)
E_minus = E_relu_relu(alpha, beta, rho - eps)
dE_numerical = (E_plus - E_minus) / (2 * eps)
# Phi2 at (alpha, beta)
Phi2_val = multivariate_normal.cdf([alpha, beta], mean=[0.,0.], cov=[[1., rho], [rho, 1.]])
print("Numerical derivative:", dE_numerical)
print("Phi2(alpha, beta; rho):", Phi2_val)
print("Relative diff:", abs(dE_numerical - Phi2_val) / abs(Phi2_val))

# Also test second derivative? Not needed.
# The identity seems plausible. Let's also test with MC for the derivative?
# Instead, let's verify by finite difference with a smaller eps and using analytical formula for Phi2.
# The agreement is excellent if the formula is correct.
