# WHY: Test corrected M formula with Monte Carlo.
import numpy as np
from scipy.stats import norm, multivariate_normal

def mc_M_correct(a, b, rho, n=2000000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    X = samples[:,0]; Y = samples[:,1]
    mask = (X > a) & (Y > b)
    return ((X - a) * (Y - b) * mask).mean()

def formula_M_correct(a, b, rho):
    s = np.sqrt(1 - rho**2)
    I00 = multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # I10 = E[ X I(X>a, Y>b) ]
    # I01 = E[ Y I(X>a, Y>b) ]
    Phi_rho_a_b = norm.cdf( (rho * a - b) / s )
    Phi_rho_b_a = norm.cdf( (rho * b - a) / s )
    I10 = norm.pdf(a) * Phi_rho_a_b + rho * norm.pdf(b) * Phi_rho_b_a
    I01 = norm.pdf(b) * Phi_rho_b_a + rho * norm.pdf(a) * Phi_rho_a_b
    # I11
    phi2 = 1/(2*np.pi*s) * np.exp( - (a**2 - 2*rho*a*b + b**2) / (2*s**2) )
    I11 = rho * I00 + rho * a * norm.pdf(a) * Phi_rho_a_b + rho * b * norm.pdf(b) * Phi_rho_b_a + (1 - rho**2) * phi2
    # M = I11 - b * I10 - a * I01 + a*b * I00   (since threshold for X is a, for Y is b)
    M = I11 - b * I10 - a * I01 + a * b * I00
    return M

np.random.seed(42)
for _ in range(5):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    rho = np.random.uniform(-0.9, 0.9)
    mc = mc_M_correct(a, b, rho, n=2000000)
    f = formula_M_correct(a, b, rho)
    print(f"a={a:.4f}, b={b:.4f}, rho={rho:.4f}: mc={mc:.8f}, f={f:.8f}, diff={mc-f:.2e}")
