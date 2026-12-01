# WHY: Test derived formulas for I11, I10, I01, I00, and M = E[(X-a)(Y-b)I(X>a,Y>b)].
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.integrate import dblquad, quad

def compute_moments_formula(a, b, rho):
    s = np.sqrt(1 - rho**2)
    # I00
    I00 = multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # I10
    Phi_rho_a_b = norm.cdf( (rho * a - b) / s )
    Phi_rho_b_a = norm.cdf( (rho * b - a) / s )
    I10 = norm.pdf(a) * Phi_rho_a_b + rho * norm.pdf(b) * Phi_rho_b_a
    # I01
    I01 = norm.pdf(b) * Phi_rho_b_a + rho * norm.pdf(a) * Phi_rho_a_b
    # I11
    phi2 = 1/(2*np.pi*s) * np.exp( - (a**2 - 2*rho*a*b + b**2) / (2*s**2) )
    I11 = rho * I00 + rho * a * norm.pdf(a) * Phi_rho_a_b + rho * b * norm.pdf(b) * Phi_rho_b_a + (1 - rho**2) * phi2
    M = I11 - a * I10 - b * I01 + a * b * I00
    return I00, I10, I01, I11, M

def mc_moments(a, b, rho, n=2000000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    X = samples[:,0]; Y = samples[:,1]
    mask = (X > a) & (Y > b)
    I00 = mask.mean()
    I10 = (X * mask).mean()
    I01 = (Y * mask).mean()
    I11 = (X * Y * mask).mean()
    M = ((X - a) * (Y - b) * mask).mean()
    return I00, I10, I01, I11, M

# test
np.random.seed(123)
for _ in range(5):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    rho = np.random.uniform(-0.9, 0.9)
    f = compute_moments_formula(a, b, rho)
    mc = mc_moments(a, b, rho, n=2000000)
    print(f"a={a:.4f}, b={b:.4f}, rho={rho:.4f}")
    print(f"  I00: mc={mc[0]:.8f}, f={f[0]:.8f}, diff={mc[0]-f[0]:.2e}")
    print(f"  I10: mc={mc[1]:.8f}, f={f[1]:.8f}, diff={mc[1]-f[1]:.2e}")
    print(f"  I01: mc={mc[2]:.8f}, f={f[2]:.8f}, diff={mc[2]-f[2]:.2e}")
    print(f"  I11: mc={mc[3]:.8f}, f={f[3]:.8f}, diff={mc[3]-f[3]:.2e}")
    print(f"  M:   mc={mc[4]:.8f}, f={f[4]:.8f}, diff={mc[4]-f[4]:.2e}")
    print()
