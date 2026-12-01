# WHY: Detailed debug of M formula vs Monte Carlo for a specific case.
import numpy as np
from scipy.stats import norm, multivariate_normal

def mc_all(a, b, rho, n=5000000):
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

def formula_all(a, b, rho):
    s = np.sqrt(1 - rho**2)
    I00 = multivariate_normal.cdf([-a, -b], mean=[0,0], cov=[[1, rho], [rho, 1]])
    Phi_rho_a_b = norm.cdf( (rho * a - b) / s )
    Phi_rho_b_a = norm.cdf( (rho * b - a) / s )
    I10 = norm.pdf(a) * Phi_rho_a_b + rho * norm.pdf(b) * Phi_rho_b_a
    I01 = norm.pdf(b) * Phi_rho_b_a + rho * norm.pdf(a) * Phi_rho_a_b
    phi2 = 1/(2*np.pi*s) * np.exp( - (a**2 - 2*rho*a*b + b**2) / (2*s**2) )
    I11 = rho * I00 + rho * a * norm.pdf(a) * Phi_rho_a_b + rho * b * norm.pdf(b) * Phi_rho_b_a + (1 - rho**2) * phi2
    M = I11 - a * I10 - b * I01 + a * b * I00
    return I00, I10, I01, I11, M

a = 0.7859
b = -0.8554
rho = -0.4917

mc = mc_all(a, b, rho, n=2000000)
f = formula_all(a, b, rho)
print("I00: mc={:.8f}, f={:.8f}, diff={:.2e}".format(mc[0], f[0], mc[0]-f[0]))
print("I10: mc={:.8f}, f={:.8f}, diff={:.2e}".format(mc[1], f[1], mc[1]-f[1]))
print("I01: mc={:.8f}, f={:.8f}, diff={:.2e}".format(mc[2], f[2], mc[2]-f[2]))
print("I11: mc={:.8f}, f={:.8f}, diff={:.2e}".format(mc[3], f[3], mc[3]-f[3]))
print("M:   mc={:.8f}, f={:.8f}, diff={:.2e}".format(mc[4], f[4], mc[4]-f[4]))

# Also compute M by direct expansion using mc components to see if expansion matches
M_exp = mc[3] - a*mc[1] - b*mc[2] + a*b*mc[0]
print("M from mc expansion: {:.8f}".format(M_exp))
print("M direct mc: {:.8f}".format(mc[4]))
