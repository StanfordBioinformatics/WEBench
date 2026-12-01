# WHY: Test the derived formulas for M = E[ max(0, v_i - c_i) max(0, v_j - c_j) ] with Monte Carlo.
import numpy as np
from scipy.stats import norm, multivariate_normal

def compute_M(c_i, c_j, rho):
    a = c_i
    b = c_j
    # I00
    I00 = multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # I10
    I10 = norm.pdf(a) * norm.cdf( (rho*a - b) / np.sqrt(1-rho**2) ) + rho * norm.pdf(b) * norm.cdf( (rho*b - a) / np.sqrt(1-rho**2) )
    # I01
    I01 = norm.pdf(b) * norm.cdf( (rho*b - a) / np.sqrt(1-rho**2) ) + rho * norm.pdf(a) * norm.cdf( (rho*a - b) / np.sqrt(1-rho**2) )
    
    alpha = rho / np.sqrt(1 - rho**2)
    beta = -b / np.sqrt(1 - rho**2)
    sqrt1palpha2 = 1.0 / np.sqrt(1 - rho**2)
    
    # S = int_a^infty phi(v) Phi(alpha v + beta) dv
    beta_over_sqrt = beta / sqrt1palpha2  # = -b
    rho_param = -alpha / sqrt1palpha2  # = -rho
    # Use Phi_2(a, beta_over_sqrt, rho_param) - careful: standard formula is for upper limit? 
    # The formula: int_{-infty}^a phi(v) Phi(alpha v + beta) dv = Phi_2( a, beta/sqrt(1+alpha^2), -alpha/sqrt(1+alpha^2) )
    # So int_a^infty = Phi(beta/sqrt(1+alpha^2)) - Phi_2(a, beta/sqrt(1+alpha^2), -alpha/sqrt(1+alpha^2))
    # Here beta/sqrt(1+alpha^2) = -b
    S = norm.cdf(beta_over_sqrt) - multivariate_normal.cdf([a, beta_over_sqrt], mean=[0,0], cov=[[1, rho_param], [rho_param, 1]])
    
    # K = int_a^infty phi(v) phi(alpha v + beta) dv
    # K = (sqrt(1-rho^2) / sqrt(2*pi)) * phi(b) * Phi( (rho b - a)/sqrt(1-rho^2) )
    K = (np.sqrt(1 - rho**2) / np.sqrt(2*np.pi)) * norm.pdf(b) * norm.cdf( (rho*b - a) / np.sqrt(1 - rho**2) )
    
    # J = (1-rho^2) * phi(a) * phi(alpha a + beta) - rho * b * K
    J = (1 - rho**2) * norm.pdf(a) * norm.pdf(alpha*a + beta) - rho * b * K
    
    # I11 = rho * S + rho * a * phi(a) * Phi(alpha a + beta) + J / sqrt(1-rho^2)
    I11 = rho * S + rho * a * norm.pdf(a) * norm.cdf(alpha*a + beta) + J / np.sqrt(1 - rho**2)
    
    M = I11 - a * I10 - b * I01 + a * b * I00
    return M

def mc_M(c_i, c_j, rho, n=2000000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    v1 = samples[:,0]; v2 = samples[:,1]
    mask = (v1 > c_i) & (v2 > c_j)
    return np.mean((v1 - c_i) * (v2 - c_j) * mask)

np.random.seed(123)
for _ in range(5):
    c_i = np.random.uniform(-2, 2)
    c_j = np.random.uniform(-2, 2)
    rho = np.random.uniform(-0.9, 0.9)
    mc = mc_M(c_i, c_j, rho, n=2000000)
    f = compute_M(c_i, c_j, rho)
    print(f"c_i={c_i:.4f}, c_j={c_j:.4f}, rho={rho:.4f}: mc={mc:.8f}, f={f:.8f}, diff={mc-f:.2e}")
