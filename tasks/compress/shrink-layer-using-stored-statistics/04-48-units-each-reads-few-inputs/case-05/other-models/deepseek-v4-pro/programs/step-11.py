# WHY: Test candidate formula for I_11 (product moment of truncated standard bivariate normal).
import numpy as np
from scipy.stats import norm, multivariate_normal

def mc_I11(a, b, rho, n=2000000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    x = samples[:,0]; y = samples[:,1]
    mask = (x > a) & (y > b)
    return (x * y * mask).mean()

def formula_I11_candidate(a, b, rho):
    # candidate: I_11 = rho * Phi2(-a,-b,rho) + rho*a*phi(a)*Phi((b - rho a)/sqrt(1-rho^2)) + rho*b*phi(b)*Phi((a - rho b)/sqrt(1-rho^2)) + (1-rho^2)*phi2(a,b,rho)
    sigma = np.sqrt(1 - rho**2)
    term1 = rho * multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    term2 = rho * a * norm.pdf(a) * norm.cdf( (b - rho * a) / sigma )
    term3 = rho * b * norm.pdf(b) * norm.cdf( (a - rho * b) / sigma )
    # bivariate pdf at (a,b)
    phi2 = 1/(2*np.pi*sigma) * np.exp( - (a**2 - 2*rho*a*b + b**2) / (2*sigma**2) )
    term4 = (1 - rho**2) * phi2
    return term1 + term2 + term3 + term4

# test random parameters
np.random.seed(42)
for _ in range(5):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    rho = np.random.uniform(-0.9, 0.9)
    mc = mc_I11(a, b, rho, n=2000000)
    f = formula_I11_candidate(a, b, rho)
    print(f"a={a:.4f}, b={b:.4f}, rho={rho:.4f}: mc={mc:.8f}, f={f:.8f}, diff={mc-f:.2e}")
