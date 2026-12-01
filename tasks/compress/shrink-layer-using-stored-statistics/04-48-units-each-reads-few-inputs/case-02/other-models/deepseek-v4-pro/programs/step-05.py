# WHY: Test the bivariate normal CDF speed and the F formula.
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

# Test multivariate_normal.cdf speed
cov = np.array([[1.0, 0.5], [0.5, 1.0]])
mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
t0 = time.time()
for _ in range(1000):
    mn.cdf([0.5, 0.3])
t1 = time.time()
print("Time for 1000 multivariate_normal.cdf calls:", t1 - t0)

# Test F formula for a case
def F_formula(mu1, mu2, rho):
    if abs(rho) > 0.9999:
        # use edge formulas
        if rho > 0:
            # rho ~ 1
            m1, m2 = mu1, mu2
            m_min = min(m1, m2)
            m_max = max(m1, m2)
            E = (1 + m1*m2) * norm.cdf(m_min) + m_max * norm.pdf(m_min)
            return E
        else:
            # rho ~ -1
            if mu1 + mu2 <= 0:
                return 0.0
            L = -mu1
            U = mu2
            if L >= U:
                return 0.0
            phi_L = norm.pdf(L)
            phi_U = norm.pdf(U)
            Phi_L = norm.cdf(L)
            Phi_U = norm.cdf(U)
            E = - (L*phi_L - U*phi_U + Phi_U - Phi_L) + (mu2 - mu1)*(phi_L - phi_U) + mu1*mu2*(Phi_U - Phi_L)
            return E
    else:
        cov = [[1.0, rho], [rho, 1.0]]
        mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
        L = mn.cdf([mu1, mu2])  # Φ_2(mu1, mu2; rho)
        phi_mu1 = norm.pdf(mu1)
        phi_mu2 = norm.pdf(mu2)
        sr = np.sqrt(1 - rho**2)
        Phi1 = norm.cdf((mu2 - rho*mu1) / sr)
        Phi2 = norm.cdf((mu1 - rho*mu2) / sr)
        M10 = phi_mu1 * Phi1 + rho * phi_mu2 * Phi2
        M01 = phi_mu2 * Phi2 + rho * phi_mu1 * Phi1
        # a = -mu1, b = -mu2
        a = -mu1
        b = -mu2
        phi_2_val = 1/(2*np.pi*sr) * np.exp(- (mu1**2 - 2*rho*mu1*mu2 + mu2**2) / (2*sr**2))
        M11 = rho * L + rho * a * M10 + rho * b * M01 + (1 - rho**2) * phi_2_val
        F_val = mu1 * mu2 * L + mu1 * M01 + mu2 * M10 + M11
        return F_val

# Test with some values
mu1 = 0.5
mu2 = -0.2
for rho in [-0.8, 0.0, 0.5, 0.9]:
    print(f"mu1={mu1}, mu2={mu2}, rho={rho}: F={F_formula(mu1, mu2, rho):.6g}")

# Compare with Monte Carlo for a case
np.random.seed(42)
n = 500000
samples = np.random.randn(n, 2)
samples[:,1] = 0.5 * samples[:,0] + np.sqrt(0.75) * samples[:,1]  # rho=0.5
t1 = samples[:,0] + mu1
t2 = samples[:,1] + mu2
mc_F = np.mean(np.maximum(t1,0) * np.maximum(t2,0))
print(f"MC estimate (n=500k): {mc_F:.6g}")
print(f"Formula: {F_formula(mu1, mu2, 0.5):.6g}")
