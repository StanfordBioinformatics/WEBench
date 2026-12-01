# WHY: Test candidate formula for I_11 with a specific case a=0, b=0, rho=0.5, using large Monte Carlo and formula.
import numpy as np
from scipy.stats import norm, multivariate_normal

def mc_I11(a, b, rho, n=5000000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    x = samples[:,0]; y = samples[:,1]
    mask = (x > a) & (y > b)
    return (x * y * mask).mean()

def formula_I11(a, b, rho):
    sigma = np.sqrt(1 - rho**2)
    term1 = rho * multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    term2 = rho * a * norm.pdf(a) * norm.cdf( (b - rho * a) / sigma )
    term3 = rho * b * norm.pdf(b) * norm.cdf( (a - rho * b) / sigma )
    # bivariate pdf at (a,b)
    phi2 = 1/(2*np.pi*sigma) * np.exp( - (a**2 - 2*rho*a*b + b**2) / (2*sigma**2) )
    term4 = (1 - rho**2) * phi2
    return term1 + term2 + term3 + term4

a=0.0; b=0.0; rho=0.5
mc = mc_I11(a,b,rho, n=2000000)
f = formula_I11(a,b,rho)
print(f"mc={mc:.8f}, formula={f:.8f}, diff={mc-f:.2e}")
# Also compute P(x>0,y>0)
p = multivariate_normal.cdf([-a,-b], mean=[0,0], cov=[[1,rho],[rho,1]])
print("P(x>0,y>0)=", p)
print("Conditional expectation:", f/p)
