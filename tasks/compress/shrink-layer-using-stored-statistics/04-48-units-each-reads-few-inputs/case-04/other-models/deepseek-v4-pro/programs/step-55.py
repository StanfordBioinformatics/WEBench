# WHY: Implement exact formulas for G and M00 for rho = ±1 and use them in the least_squares optimization over L (Cholesky factor) to match v1 and v2 exactly. This should help find the true Sigma.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
from scipy.linalg import sqrtm
import time
import sys

# Load data
precomp = np.load('/work/precomp.npz')
W1 = precomp['W1']
W2 = precomp['W2']
v1 = precomp['v1']
v2 = precomp['v2']
g1 = precomp['g1']
be1 = precomp['be1']
g2 = precomp['g2']
m1 = precomp['m1']
b1 = precomp['b1']
n = 12
p = 48
q = 96

# Marginal parameters
sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Load pair indices
opt = np.load('/work/opt_data.npz')
iu0 = opt['iu0']
iu1 = opt['iu1']
a_i = opt['a_i']
a_k = opt['a_k']
sigma_i = opt['sigma_i']
sigma_k = opt['sigma_k']
mu_i_marg = opt['mu_i_marg']
mu_k_marg = opt['mu_k_marg']
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k
W2_i = W2[:, iu0]
W2_k = W2[:, iu1]
coeff = sigma_prod[None, :] * W2_i * W2_k  # (96, 1128)
v2_diag = (W2**2) @ var_h_marg

# Precompute indices where |rho| is close to 1? We'll handle dynamically.

# Function to compute G and M00 for a single pair
def G_M00_single(a, b, rho):
    """Compute G = E[max(0, Z1+a) max(0, Z2+b)] and M00 = P(Z1<=a, Z2<=b) for std bivariate normal."""
    if rho == 1.0:
        a_min = min(a, b)
        a_max = max(a, b)
        G = norm.cdf(a_min) * (1 + a_min * a_max) + a_max * norm.pdf(a_min)
        M00 = norm.cdf(a_min)
        return G, M00
    elif rho == -1.0:
        # Z2 = -Z1
        # Product non-zero when Z1 > -a and Z1 < b.
        lower = -a
        upper = b
        if lower >= upper:
            G = 0.0
            M00 = 0.0
        else:
            # Integrate (z+a)(-z+b) from lower to upper
            # G = ∫_{lower}^{upper} (-z^2 + (b-a)z + ab) φ(z) dz
            # Use truncated moments: I0, I1, I2
            # I0 = Phi(upper) - Phi(lower)
            I0 = norm.cdf(upper) - norm.cdf(lower)
            # I1 = φ(lower) - φ(upper)
            I1 = norm.pdf(lower) - norm.pdf(upper)
            # I2 = lower*φ(lower) - upper*φ(upper) + I0
            I2 = lower * norm.pdf(lower) - upper * norm.pdf(upper) + I0
            G = -I2 + (b - a) * I1 + a * b * I0
            M00 = I0
        return G, M00
    else:
        # General case: use scipy
        if abs(rho) >= 1.0:
            rho = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
        delta = np.sqrt(1 - rho**2)
        cov = [[1, rho], [rho, 1]]
        M00 = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov, allow_singular=True)
        phi_a = norm.pdf(a)
        phi_b = norm.pdf(b)
        Phi_a_rb = norm.cdf((a - rho * b) / delta)
        Phi_b_ra = norm.cdf((b - rho * a) / delta)
        phi_a_rb = norm.pdf((a - rho * b) / delta)
        M10 = phi_a * Phi_b_ra + rho * phi_b * Phi_a_rb
        M01 = phi_b * Phi_a_rb + rho * phi_a * Phi_b_ra
        M11 = rho * M00 - rho * b * phi_b * Phi_a_rb - rho * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
        G = M11 + b * M10 + a * M01 + a * b * M00
        return G, M00

# Vectorized version for arrays (not fully vectorized due to scipy calls, but we loop)
def compute_G_M00_vectorized(a_vec, b_vec, rho_vec):
    n = len(a_vec)
    G = np.empty(n)
    M00 = np.empty(n)
    for i in range(n):
        G[i], M00[i] = G_M00_single(a_vec[i], b_vec[i], rho_vec[i])
    return G, M00

# Function to compute residuals from L_flat
def residuals_from_L(L_flat):
    # Build L
    L = np.zeros((n, n))
    idx = 0
    for i in range(n):
        L[i, i] = np.exp(L_flat[idx])  # positive diagonal
        idx += 1
        for j in range(i+1, n):
            L[i, j] = L_flat[idx]
            idx += 1
    Sigma = L @ L.T
    # v1 residual
    C = W1 @ Sigma @ W1.T
    v1_pred = np.diag(C)
    res_v1 = (v1_pred - v1) / np.sqrt(v1)  # scale for better conditioning
    # Compute correlation matrix R
    # Avoid division by zero (v1_pred should be positive)
    v1_pred_safe = np.maximum(v1_pred, 1e-12)
    R = C / np.sqrt(v1_pred_safe[:, None] * v1_pred_safe[None, :])
    # Clip R to valid range? No, if Sigma is PSD, R should be valid, but numerically may exceed 1 slightly.
    # Compute rho for each pair
    R_off = R[iu0, iu1]
    Sgn = np.sign(g1[:, None] * g1[None, :])
    rho_off = Sgn[iu0, iu1] * R_off
    # Clip to [-1, 1] exactly? We'll use exact formulas for |rho| close to 1.
    # For numerical stability, clip but then use exact formulas.
    rho_off_clipped = np.clip(rho_off, -1.0, 1.0)
    # Use exact formulas for all? We'll use the general function which handles rho=±1.
    G_off, M00_off = compute_G_M00_vectorized(a_i, a_k, rho_off_clipped)
    Cov_h_off = sigma_prod * (G_off - mu_prod)
    # v2 residual
    v2_off = 2 * np.sum(coeff * (G_off - mu_prod), axis=1)
    v2_pred = v2_diag + v2_off
    res_v2 = (v2_pred - v2) / np.sqrt(v2)
    # Combine residuals
    return np.concatenate([res_v1, res_v2])

# Initial L from nearest PSD of Sigma0
precomp = np.load('/work/precomp.npz')
Sigma0 = precomp['Sigma0']
w, V = np.linalg.eigh(Sigma0)
w_pos = np.maximum(w, 1e-6)
Sigma0_pd = V @ np.diag(w_pos) @ V.T
L0 = np.linalg.cholesky(Sigma0_pd)
L0_flat = []
for i in range(n):
    L0_flat.append(np.log(L0[i,i]))
    for j in range(i+1, n):
        L0_flat.append(L0[i,j])
L0_flat = np.array(L0_flat)

print("Initial residual norm:", np.linalg.norm(residuals_from_L(L0_flat)))
print("Number of residuals:", len(residuals_from_L(L0_flat)))
print("Number of parameters:", len(L0_flat))

# Run least_squares with 'trf' and finite differences
print("Starting optimization...")
t0 = time.time()
res = least_squares(residuals_from_L, L0_flat, method='trf', 
                    max_nfev=200, xtol=1e-12, ftol=1e-12, gtol=1e-12,
                    verbose=2)
t1 = time.time()
print("Optimization finished in {:.2f}s".format(t1-t0))
print("Final residual norm:", np.linalg.norm(res.fun))
# Save the result
np.savez('/work/L_opt.npz', L_flat=res.x)
print("Saved L_opt")

# Compute final Sigma and tail sum
L_opt_flat = res.x
L_opt = np.zeros((n, n))
idx = 0
for i in range(n):
    L_opt[i, i] = np.exp(L_opt_flat[idx])
    idx += 1
    for j in range(i+1, n):
        L_opt[i, j] = L_opt_flat[idx]
        idx += 1
Sigma_opt = L_opt @ L_opt.T
print("Eigenvalues of Sigma_opt:", np.linalg.eigvalsh(Sigma_opt))
print("Min eigenvalue:", np.min(np.linalg.eigvalsh(Sigma_opt)))

# Compute Cov_h for this Sigma
C_opt = W1 @ Sigma_opt @ W1.T
v1_pred_opt = np.diag(C_opt)
print("Max v1 residual:", np.max(np.abs(v1_pred_opt - v1)))
R_opt = C_opt / np.sqrt(v1_pred_opt[:, None] * v1_pred_opt[None, :])
rho_off_opt = np.sign(g1[iu0] * g1[iu1]) * R_opt[iu0, iu1]
rho_off_opt = np.clip(rho_off_opt, -1.0, 1.0)
G_opt, M00_opt = compute_G_M00_vectorized(a_i, a_k, rho_off_opt)
Cov_h_off_opt = sigma_prod * (G_opt - mu_prod)
Cov_h_opt = np.diag(var_h_marg)
Cov_h_opt[iu0, iu1] = Cov_h_off_opt
Cov_h_opt[iu1, iu0] = Cov_h_off_opt
# Check PSD
w_cov, V_cov = np.linalg.eigh(Cov_h_opt)
print("Min eigenvalue of Cov_h_opt:", np.min(w_cov))
if np.min(w_cov) < -1e-8:
    w_cov = np.maximum(w_cov, 0)
    Cov_h_opt = V_cov @ np.diag(w_cov) @ V_cov.T
    print("Projected to PSD.")

# Tail sum
D = (g2**2) / v2
Dsqrt = np.sqrt(D)
try:
    L_cov = np.linalg.cholesky(Cov_h_opt)
except:
    L_cov = sqrtm(Cov_h_opt).real
M_opt = Dsqrt[:, None] * (W2 @ L_cov)
_, S_opt, _ = np.linalg.svd(M_opt, full_matrices=False)
tail_opt = np.sum(S_opt[12:]**2)
denom = np.sum(g2**2)
print("Tail sum:", tail_opt)
print("Relative error:", tail_opt / denom)
print("Gate:", 0.08334)
