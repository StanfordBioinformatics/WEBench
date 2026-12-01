# WHY: Compute the expected relative error under the estimated Cov_h for the current beta.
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
g2 = np.load('/work/precomp.npz')['g2']
iu0 = data['iu0']
iu1 = data['iu1']
p = data['p'].item()
q = data['q'].item()

# Load beta
beta_data = np.load('/work/beta_opt.npz')
beta = beta_data['beta']

# Compute rho from beta
rho = base_rho + delta_rho.T @ beta
rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)

# Compute Cov_h off-diagonals
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

delta = np.sqrt(1 - rho_clip**2)
Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)

M00 = np.empty_like(rho_clip)
for idx in range(len(rho_clip)):
    cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
    M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)

M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
Cov_h_off = sigma_prod * (G - mu_prod)

# Build Cov_h matrix
Cov_h = np.diag(var_h_marg)
Cov_h[iu0, iu1] = Cov_h_off
Cov_h[iu1, iu0] = Cov_h_off

# Check PSD
eig = np.linalg.eigvalsh(Cov_h)
print("Min eigenvalue of Cov_h:", np.min(eig))
if np.min(eig) < -1e-8:
    print("Warning: Cov_h not PSD, adjusting...")
    # Project to nearest PSD
    w, V = np.linalg.eigh(Cov_h)
    w = np.maximum(w, 0)
    Cov_h = V @ np.diag(w) @ V.T
    print("Min eigenvalue after fix:", np.min(np.linalg.eigvalsh(Cov_h)))

# Compute D^{1/2} W2 Cov_h^{1/2}
D = (g2**2) / v2
Dsqrt = np.sqrt(D)
# Cov_h sqrt via cholesky if possible, else use sqrtm
try:
    L = np.linalg.cholesky(Cov_h)
except:
    L = sqrtm(Cov_h)
    # sqrtm returns complex? hopefully real.
    L = L.real
M = Dsqrt[:, None] * (W2 @ L)
U_m, S_m, Vt_m = np.linalg.svd(M, full_matrices=False)
r = 12
tail_sq = np.sum(S_m[r:]**2)
denom = np.sum(g2**2)
error = tail_sq / denom
print(f"Singular values of D^{1/2} W2 L:")
print(S_m[:20])
print(f"Tail sum squares: {tail_sq:.6f}")
print(f"Denom sum g2^2: {denom:.6f}")
print(f"Expected relative error (under this Cov_h): {error:.6f}")
print(f"Gate: {0.08334}")
