# WHY: Test formulas for truncated bivariate normal moments I1_x, I1_y, I2.
import numpy as np
from scipy.stats import norm, multivariate_normal

def mc_moments(a, b, r, n=200000):
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, r], [r, 1]]
    samples = np.random.multivariate_normal(mean, cov, n)
    v1 = samples[:,0]; v2 = samples[:,1]
    mask = (v1 > a) & (v2 > b)
    I0 = mask.mean()
    I1_x = (v1 * mask).mean()
    I1_y = (v2 * mask).mean()
    I2 = (v1 * v2 * mask).mean()
    return I0, I1_x, I1_y, I2

def formula_I1_x(a, b, r):
    # from some known formula: E[v1 I(v1>a, v2>b)] = phi(a) * Phi( (r*a - b)/sqrt(1-r^2) ) + r * phi(b) * Phi( (r*b - a)/sqrt(1-r^2) )? Let's test variations.
    sigma = np.sqrt(1 - r**2)
    # Try common formula:
    term1 = norm.pdf(a) * norm.cdf( (r*a - b) / sigma )
    term2 = r * norm.pdf(b) * norm.cdf( (r*b - a) / sigma )
    return term1 + term2

def formula_I1_y(a, b, r):
    sigma = np.sqrt(1 - r**2)
    term1 = norm.pdf(b) * norm.cdf( (r*b - a) / sigma )
    term2 = r * norm.pdf(a) * norm.cdf( (r*a - b) / sigma )
    return term1 + term2

# Test random parameters
np.random.seed(123)
for _ in range(5):
    a = np.random.uniform(-2, 2)
    b = np.random.uniform(-2, 2)
    r = np.random.uniform(-0.9, 0.9)
    mc = mc_moments(a, b, r, n=1000000)
    f1x = formula_I1_x(a, b, r)
    f1y = formula_I1_y(a, b, r)
    print(f"a={a:.3f}, b={b:.3f}, r={r:.3f}")
    print(f"  I1_x: mc={mc[1]:.6f}, f={f1x:.6f}, diff={mc[1]-f1x:.6e}")
    print(f"  I1_y: mc={mc[2]:.6f}, f={f1y:.6f}, diff={mc[2]-f1y:.6e}")
