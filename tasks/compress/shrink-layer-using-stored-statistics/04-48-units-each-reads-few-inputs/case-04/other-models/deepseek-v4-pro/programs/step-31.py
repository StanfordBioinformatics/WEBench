# WHY: Debug the error: check min and max of rho_off and clip correctly.
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

data = np.load('/work/precomp.npz')
v1 = data['v1']
g1 = data['g1']
be1 = data['be1']

p = 48
sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

iu = data['iu']
iu0 = iu[0]
iu1 = iu[1]
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
C0_off = data['C0_off']
Sgn = data['Sgn']
Sgn_off = Sgn[iu0, iu1]

v1_i = v1[iu0]
v1_k = v1[iu1]
R0_off = C0_off / np.sqrt(v1_i * v1_k)

rho_off = Sgn_off * R0_off
print("rho_off min:", np.min(rho_off), "max:", np.max(rho_off))
print("Number of |rho| >= 1:", np.sum(np.abs(rho_off) >= 1.0))
print("Any NaN:", np.any(np.isnan(rho_off)))
# Check if any are exactly 1 or -1
print("Number with rho == 1:", np.sum(rho_off == 1.0))
print("Number with rho == -1:", np.sum(rho_off == -1.0))
# The error may come from multivariate_normal.cdf with allow_singular=False when rho is close to 1 but not exactly? Let's test a specific case.
idx = np.argmax(rho_off)
print("Max rho index:", idx, "value:", rho_off[idx])
print("a_i, a_k:", a_i[idx], a_k[idx])
# Test cdf at that point
try:
    pval = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=[[1, rho_off[idx]], [rho_off[idx], 1]])
    print("cdf success:", pval)
except Exception as e:
    print("cdf error:", e)
    # Try with allow_singular
    pval = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=[[1, rho_off[idx]], [rho_off[idx], 1]], allow_singular=True)
    print("cdf with allow_singular:", pval)
