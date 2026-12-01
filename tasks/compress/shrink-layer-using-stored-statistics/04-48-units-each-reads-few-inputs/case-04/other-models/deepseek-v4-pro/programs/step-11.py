# WHY: Derive the formula for E[max(0, Z1+a) max(0, Z2+b)] by numerical integration and compare with candidate formulas.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad
import time

def F_numerical(a, b, r):
    # E[ max(0, Z1+a) max(0, Z2+b) ] where (Z1, Z2) std bivariate normal with correlation r
    # = ∫_{-a}^{∞} ∫_{-b}^{∞} (z1+a)(z2+b) φ_2(z1,z2) dz1 dz2
    # Use dblquad
    def integrand(z2, z1):
        return (z1 + a) * (z2 + b) * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    # limits: z1 from -a to inf, z2 from -b to inf
    # dblquad: inner integral first? The signature is dblquad(func, a, b, gfun, hfun).
    # It integrates func(y, x) for x from a to b, y from gfun(x) to hfun(x).
    # We'll do x = z1, y = z2.
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-8, epsrel=1e-8)
    return res

def M10_numerical(a, b, r):
    # E[ Z1 I(Z1 > -a, Z2 > -b) ]
    def integrand(z2, z1):
        return z1 * multivariate_normal.pdf([z1, z2], mean=[0,0], cov=[[1, r], [r, 1]])
    res, err = dblquad(lambda y, x: integrand(y, x),
                       -a, np.inf, lambda x: -b, lambda x: np.inf, epsabs=1e-8, epsrel=1e-8)
    return res

def M00_numerical(a, b, r):
    # P(Z1 > -a, Z2 > -b) = Phi_2(a, b, r) (by symmetry)
    return multivariate_normal.cdf([a, b], mean=[0,0], cov=[[1, r], [r, 1]])

def M10_formula(a, b, r):
    # from earlier: phi(a)*Phi((b - r*a)/sqrt(1-r^2)) + r*phi(b)*Phi((a - r*b)/sqrt(1-r^2))
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi1 = norm.cdf((b - r * a) / np.sqrt(1 - r**2))
    Phi2 = norm.cdf((a - r * b) / np.sqrt(1 - r**2))
    return phi_a * Phi1 + r * phi_b * Phi2

# Test a few points
test_vals = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (1.0, -0.5, 0.3), (-1.0, 2.0, -0.5), (0.5, 0.5, 0.9)]
for a, b, r in test_vals:
    Fnum = F_numerical(a, b, r)
    M10num = M10_numerical(a, b, r)
    M10form = M10_formula(a, b, r)
    M00 = M00_numerical(a, b, r)
    M01num = M10_numerical(b, a, r)  # symmetry
    M01form = M10_formula(b, a, r)
    # Compute M11 from F: F = M11 + b M10 + a M01 + a b M00 => M11 = F - b M10 - a M01 - a b M00
    M11num = Fnum - b * M10num - a * M01num - a * b * M00
    print(f"a={a:.3f}, b={b:.3f}, r={r:.3f}:")
    print(f"  F={Fnum:.8f}, M10num={M10num:.8f}, M10form={M10form:.8f}, diff={M10num-M10form:.2e}")
    print(f"  M00={M00:.8f}")
    print(f"  M11num={M11num:.8f}")
    # Let's also compute a candidate formula for M11.
    # Candidate: M11 = r * Phi_2(a,b,r) + sqrt(1-r^2) * phi(a) * phi(b) / (2*pi?) 
    # Actually, I recall: M11 = r * Phi_2(a,b,r) + sqrt(1-r^2) * phi_2(a,b,r)? No.
    # Let's try: M11_form = r * M00 + sqrt(1-r^2) * norm.pdf(a) * norm.pdf(b) / (2*np.pi)
    # Or maybe: M11 = r * Phi_2(a,b,r) + (1-r^2) * phi(a) * phi(b) / (2*pi)?
    cand1 = r * M00 + np.sqrt(1 - r**2) * norm.pdf(a) * norm.pdf(b) / (2 * np.pi)
    cand2 = r * M00 + (1 - r**2) * norm.pdf(a) * norm.pdf(b) / (2 * np.pi)
    cand3 = r * M00 + np.sqrt(1 - r**2) * norm.pdf(a) * norm.pdf(b)
    print(f"  Candidate M11: cand1={cand1:.8f}, cand2={cand2:.8f}, cand3={cand3:.8f}")
    # Also, maybe M11 = r * M00 + sqrt(1-r^2) * phi(a) * phi(b) / (2*pi) * something?
