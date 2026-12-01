# WHY: Test the Rosenbaum-style formula for M11 = E[ U V I_{U>h, V>k} ] and then for E[max(0,X)max(0,Y)].
import numpy as np
from scipy.stats import norm, multivariate_normal

def bivariate_Phi2(h, k, rho):
    # P(U <= h, V <= k) for standard bivariate normal with corr rho
    if abs(rho) > 1 - 1e-14:
        rho = np.clip(rho, -1+1e-14, 1-1e-14)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
    return mn.cdf([h, k])

def M10_M01_M11(h, k, rho):
    # h, k are the lower bounds for U and V: I_{U>h, V>k}
    # returns L = P(U>h, V>k), M10 = E[U I_{U>h, V>k}], M01 = E[V I_{U>h, V>k}], M11 = E[U V I_{U>h, V>k}]
    # Use Rosenbaum formulas
    L = bivariate_Phi2(-h, -k, rho)  # P(U>h, V>k) = P(-U < -h, -V < -k) = Phi2(-h, -k; rho) because (-U,-V) has same dist.
    # Actually careful: P(U>h, V>k) = 1 - Phi(h) - Phi(k) + Phi2(h,k; rho) = Phi2(-h, -k; rho). Yes.
    sr = np.sqrt(1 - rho**2)
    phi_h = norm.pdf(h)
    phi_k = norm.pdf(k)
    # M10
    M10 = phi_h * norm.cdf((rho*h - k)/sr) + rho * phi_k * norm.cdf((rho*k - h)/sr)
    # M01 by symmetry
    M01 = phi_k * norm.cdf((rho*k - h)/sr) + rho * phi_h * norm.cdf((rho*h - k)/sr)
    # M11
    phi2_hk = 1.0/(2*np.pi*sr) * np.exp(- (h**2 - 2*rho*h*k + k**2)/(2*sr**2))
    # Rosenbaum conditional formula: E[UV | U>h, V>k] = rho + ( (1-rho^2)*phi2 + rho*(h*phi_h*Phi((k - rho h)/sr) + k*phi_k*Phi((h - rho k)/sr) ) ) / L
    # So M11 = L * that = rho*L + (1-rho^2)*phi2 + rho*( h*phi_h*Phi((k - rho h)/sr) + k*phi_k*Phi((h - rho k)/sr) )
    term1 = rho * L
    term2 = (1 - rho**2) * phi2_hk
    term3 = rho * ( h * phi_h * norm.cdf((k - rho*h)/sr) + k * phi_k * norm.cdf((h - rho*k)/sr) )
    M11 = term1 + term2 + term3
    return L, M10, M01, M11

def E_maxX_maxY(a, b, rho):
    # X = a + U, Y = b + V
    h = -a
    k = -b
    L, M10, M01, M11 = M10_M01_M11(h, k, rho)
    # E[max(0,X) max(0,Y)] = E[(U+a)(V+b) I_{U>h, V>k}] = M11 + a*M01 + b*M10 + a*b*L
    return M11 + a*M01 + b*M10 + a*b*L

# Test with Monte Carlo
np.random.seed(0)
n = 500000
for rho in [-0.8, -0.5, 0.0, 0.5, 0.9]:
    z = np.random.randn(n, 2)
    z[:,1] = rho * z[:,0] + np.sqrt(1 - rho**2) * z[:,1]
    U = z[:,0]
    V = z[:,1]
    a = 0.3
    b = -0.2
    mc = np.mean(np.maximum(U + a, 0) * np.maximum(V + b, 0))
    an = E_maxX_maxY(a, b, rho)
    print(f"rho={rho:.1f}: MC={mc:.6f}, analytic={an:.6f}, diff={mc-an:.6f}")
