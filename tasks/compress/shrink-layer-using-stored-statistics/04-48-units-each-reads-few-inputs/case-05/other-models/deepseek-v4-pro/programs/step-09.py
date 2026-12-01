# WHY: Numerically validate formulas for truncated bivariate normal moments (I0, I1_x, I1_y, I2) to use later for computing Cov(h).
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.stats import norm as normal

def truncated_moments_mc(rho, h, k, n_samples=200000):
    # sample from standard bivariate normal with correlation rho
    np.random.seed(0)
    mean = [0,0]
    cov = [[1, rho], [rho, 1]]
    samples = np.random.multivariate_normal(mean, cov, n_samples)
    x = samples[:,0]
    y = samples[:,1]
    mask = (x > h) & (y > k)
    I0 = mask.mean()
    I1_x = (x * mask).mean()
    I1_y = (y * mask).mean()
    I2 = (x * y * mask).mean()
    return I0, I1_x, I1_y, I2

def I0_formula(h, k, rho):
    # P(x > h, y > k) = Phi2( -h, -k, rho) because of symmetry? Actually, standard bivariate normal CDF with upper limits? 
    # P(x > h, y > k) = 1 - Phi(h) - Phi(k) + Phi2(h, k, rho)? That's for lower. 
    # For standard normal, P(x > h, y > k) = P(x < -h, y < -k) = Phi2(-h, -k, rho). Let's use multivariate_normal.cdf
    return multivariate_normal.cdf([-h, -k], mean=[0,0], cov=[[1, rho], [rho, 1]])

def I1_x_formula(h, k, rho):
    # E[ x I(x>h, y>k) ]
    a = h
    b = k
    sigma = np.sqrt(1 - rho**2)
    term1 = norm.pdf(a) * norm.cdf( (b - rho*a) / sigma )
    term2 = rho * norm.pdf(b) * norm.cdf( (a - rho*b) / sigma )
    return term1 + term2

def I1_y_formula(h, k, rho):
    a = h
    b = k
    sigma = np.sqrt(1 - rho**2)
    term1 = norm.pdf(b) * norm.cdf( (a - rho*b) / sigma )
    term2 = rho * norm.pdf(a) * norm.cdf( (b - rho*a) / sigma )
    return term1 + term2

def I2_formula(h, k, rho):
    a = h
    b = k
    sigma = np.sqrt(1 - rho**2)
    # Use the formula from known literature or derive
    # Let's try a candidate formula
    # I2 = rho * I0 + rho * a * I1_x? No.
    # Actually, I recall: I2 = rho * I0 + rho*a*phi(a)*Phi((b-rho a)/sigma) + rho*b*phi(b)*Phi((a-rho b)/sigma) + (1-rho^2) * phi2(a,b,rho)
    # where phi2 is the bivariate normal pdf.
    # Let's test.
    phi2 = multivariate_normal.pdf([a, b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    term = rho * I0_formula(h, k, rho) + rho * a * norm.pdf(a) * norm.cdf((b - rho*a)/sigma) + rho * b * norm.pdf(b) * norm.cdf((a - rho*b)/sigma) + (1 - rho**2) * phi2
    return term

# Test with some random parameters
np.random.seed(42)
for _ in range(5):
    rho = np.random.uniform(-0.9, 0.9)
    h = np.random.uniform(-2, 2)
    k = np.random.uniform(-2, 2)
    mc = truncated_moments_mc(rho, h, k, n_samples=500000)
    f0 = I0_formula(h, k, rho)
    f1x = I1_x_formula(h, k, rho)
    f1y = I1_y_formula(h, k, rho)
    f2 = I2_formula(h, k, rho)
    print(f"rho={rho:.3f}, h={h:.3f}, k={k:.3f}")
    print(f"  I0: mc={mc[0]:.6f}, f={f0:.6f}, diff={mc[0]-f0:.6e}")
    print(f"  I1_x: mc={mc[1]:.6f}, f={f1x:.6f}, diff={mc[1]-f1x:.6e}")
    print(f"  I1_y: mc={mc[2]:.6f}, f={f1y:.6f}, diff={mc[2]-f1y:.6e}")
    print(f"  I2: mc={mc[3]:.6f}, f={f2:.6f}, diff={mc[3]-f2:.6e}")
