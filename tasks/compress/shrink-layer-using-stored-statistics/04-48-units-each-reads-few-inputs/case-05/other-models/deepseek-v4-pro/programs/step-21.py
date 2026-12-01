# WHY: Precompute the function M(rho) for each pair (i,j) using exact formulas, and create interpolation tables.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.interpolate import interp1d

W1 = W['W1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n_h = 48
n_out = 96

# Fixed quantities
c = -be1 / g1  # thresholds (48)
# Marginal expectations
E_relu = norm.pdf(c) - c * (1 - norm.cdf(c))  # E[(X - c)_+] with X ~ N(0,1)
E_h = g1 * E_relu  # (48)
Var_h_marginal = g1**2 * (E_relu * (1 + c**2) + c * norm.pdf(c) - E_relu**2)  # not needed directly

# Precompute M(rho) for each pair (i,j) with i <= j
# We'll store interpolation functions.
rho_grid = np.linspace(-1, 1, 201)  # 201 points
M_interp = {}  # dict (i,j) -> interpolator

def compute_M_exact(ci, cj, rho):
    if rho >= 1.0:
        rho = 1.0 - 1e-12
    if rho <= -1.0:
        rho = -1.0 + 1e-12
    s = np.sqrt(1 - rho**2)
    # I00
    I00 = multivariate_normal.cdf([-ci, -cj], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # I10, I01
    phi_ci = norm.pdf(ci)
    phi_cj = norm.pdf(cj)
    Phi_rho_ci_cj = norm.cdf( (rho * ci - cj) / s )
    Phi_rho_cj_ci = norm.cdf( (rho * cj - ci) / s )
    I10 = phi_ci * Phi_rho_ci_cj + rho * phi_cj * Phi_rho_cj_ci
    I01 = phi_cj * Phi_rho_cj_ci + rho * phi_ci * Phi_rho_ci_cj
    # I11
    phi2 = 1/(2*np.pi*s) * np.exp( - (ci**2 - 2*rho*ci*cj + cj**2) / (2*s**2) )
    I11 = rho * I00 + rho * ci * phi_ci * Phi_rho_ci_cj + rho * cj * phi_cj * Phi_rho_cj_ci + (1 - rho**2) * phi2
    # M = E[(X - ci)_+ (Y - cj)_+] = I11 - ci * I01 - cj * I10 + ci * cj * I00
    M = I11 - ci * I01 - cj * I10 + ci * cj * I00
    return M

# Precompute M for all pairs on rho_grid
print("Precomputing M for all pairs...")
import time
t0 = time.time()
for i in range(n_h):
    for j in range(i, n_h):
        ci = c[i]
        cj = c[j]
        M_vals = np.array([compute_M_exact(ci, cj, rho) for rho in rho_grid])
        # linear interpolation
        interp = interp1d(rho_grid, M_vals, kind='linear', bounds_error=False, fill_value=(M_vals[0], M_vals[-1]))
        M_interp[(i,j)] = interp
        if i != j:
            M_interp[(j,i)] = interp  # symmetric
print(f"Precomputation done in {time.time()-t0:.2f} seconds")
