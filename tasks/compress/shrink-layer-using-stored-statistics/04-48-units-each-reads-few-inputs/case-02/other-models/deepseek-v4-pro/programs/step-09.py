# WHY: Derive and test the formula for E[relu(U+a) relu(V+b)] for bivariate standard normal (U,V) with correlation rho.
import numpy as np
from scipy.stats import norm, multivariate_normal

def F_analytic(a, b, rho):
    # returns E[ max(0, U+a) max(0, V+b) ] where U,V ~ N(0,1) with corr rho
    if abs(rho) > 1 - 1e-14:
        rho = np.clip(rho, -1+1e-14, 1-1e-14)
    # compute L = Phi2(a, b; rho) = P(U <= a, V <= b) because P(U > -a, V > -b) = Phi2(a,b;rho)
    # Actually careful: P(U > -a, V > -b) = P(-U < a, -V < b) = P(U < a, V < b) = Phi2(a,b;rho)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
    L = mn.cdf([a, b])
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    sr = np.sqrt(1 - rho**2)
    A = (b - rho * a) / sr  # argument for Phi
    B = (a - rho * b) / sr
    Phi_A = norm.cdf(A)
    Phi_B = norm.cdf(B)
    M10 = phi_a * Phi_A + rho * phi_b * Phi_B
    M01 = phi_b * Phi_B + rho * phi_a * Phi_A
    # phi2 at (a,b)
    phi2_ab = 1.0/(2*np.pi*sr) * np.exp(- (a**2 - 2*rho*a*b + b**2)/(2*sr**2))
    F_val = L * (rho + a * b) + M10 * (b - rho * a) + M01 * (a - rho * b) + (1 - rho**2) * phi2_ab
    return F_val

# Quick test with Monte Carlo
np.random.seed(0)
n = 500000
for rho in [-0.8, -0.5, 0.0, 0.5, 0.9]:
    # generate standard bivariate normal with correlation rho
    z = np.random.randn(n, 2)
    z[:,1] = rho * z[:,0] + np.sqrt(1 - rho**2) * z[:,1]
    U = z[:,0]
    V = z[:,1]
    a = 0.3
    b = -0.2
    mc = np.mean(np.maximum(U + a, 0) * np.maximum(V + b, 0))
    an = F_analytic(a, b, rho)
    print(f"rho={rho:.1f}: MC={mc:.6f}, analytic={an:.6f}, diff={mc-an:.6f}")
