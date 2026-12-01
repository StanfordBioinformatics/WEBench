# WHY: Compute the expected error for the simple rank-12 SVD of W2 (unweighted) under our estimated Cov_h.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import sqrtm

# Load data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']
delta_rho = data['delta_rho']
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
var_h_marg = data['var_h_marg']
W2 = data['W2']
v2 = data['v2']
iu0 = data['iu0']
iu1 = data['iu1']
g2 = np.load('/work/precomp.npz')['g2']
D = (g2**2) / v2

# Compute Cov_h for best beta
beta_data = np.load('/work/beta_best2.npz')
beta = beta_data['beta']

rho = base_rho + delta_rho.T @ beta
rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
delta = np.sqrt(1 - rho_clip**2)
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
M00 = np.empty(len(rho_clip))
for idx in range(len(rho_clip)):
    cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
    M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
Cov_h_off = sigma_prod * (G - mu_prod)

Cov_h = np.diag(var_h_marg)
Cov_h[iu0, iu1] = Cov_h_off
Cov_h[iu1, iu0] = Cov_h_off
w, V_eig = np.linalg.eigh(Cov_h)
if np.min(w) < -1e-8:
    w = np.maximum(w, 0)
    Cov_h = V_eig @ np.diag(w) @ V_eig.T

# Unweighted SVD of W2
U_w, s_w, Vt_w = np.linalg.svd(W2, full_matrices=False)
r = 12
U_simple = U_w[:, :r] * np.sqrt(s_w[:r])
V_simple = np.sqrt(s_w[:r])[:, None] * Vt_w[:r, :]

# Compute expected error: Tr( D (W2 - U V) Cov_h (W2 - U V)^T )
diff = W2 - U_simple @ V_simple
M_err = D[:, None] * (diff @ Cov_h @ diff.T)  # (96,96) then diag? Actually we need trace.
err = np.sum(D * np.diag(diff @ Cov_h @ diff.T))  # same as Tr(D diff Cov_h diff^T)
# Simpler: err = np.trace(diff.T @ np.diag(D) @ diff @ Cov_h) but careful.
err2 = np.trace(D[:, None] * (diff @ Cov_h @ diff.T))  # wrong if D is vector
# Let's do: Tr( D (W2 - UV) Cov_h (W2 - UV)^T ) = sum_j D_j * ( (W2 - UV) Cov_h (W2 - UV)^T )_{jj}
temp = diff @ Cov_h  # (96,48)
err_val = np.sum(D * np.sum(temp * diff, axis=1))  # diag(temp @ diff.T) = sum(temp * diff, axis=1)
print("Error for unweighted SVD under estimated Cov_h:", err_val)
denom = np.sum(g2**2)
print("Relative error:", err_val / denom)

# Also compute optimal error for this Cov_h (tail sum)
try:
    L = np.linalg.cholesky(Cov_h)
except:
    L = sqrtm(Cov_h).real
M_opt = np.sqrt(D)[:, None] * (W2 @ L)
_, S_opt, _ = np.linalg.svd(M_opt, full_matrices=False)
tail_opt = np.sum(S_opt[12:]**2)
print("Optimal tail sum:", tail_opt)
print("Optimal relative error:", tail_opt / denom)
