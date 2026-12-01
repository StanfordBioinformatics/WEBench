# WHY: Find a PSD Sigma that approximately satisfies v1, as initial guess for optimization.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import lstsq, cholesky, eigh
from scipy.optimize import least_squares

# Load arrays
W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n_in = 12
n_h = 48
n_out = 96

# Fixed quantities
c = -be1 / g1  # thresholds for w (48)
# Marginal expectations of (w_i - c_i)_+
E_relu = norm.pdf(c) - c * (1 - norm.cdf(c))  # (48)
# Marginal second moment E[(w_i - c_i)_+^2] (not needed directly for covariance but for variance)
# Actually, variance of (w_i - c_i)_+ can be computed, but we will compute Cov_h via M.

# Build linear system for v1
lt_idx = {}
k = 0
for a in range(n_in):
    for b in range(a+1):
        lt_idx[(a,b)] = k
        k += 1
num_lt = k
A = np.zeros((n_h, num_lt))
for i in range(n_h):
    for a in range(n_in):
        for b in range(a+1):
            if a == b:
                A[i, lt_idx[(a,b)]] = W1[i,a] * W1[i,b]
            else:
                A[i, lt_idx[(a,b)]] = 2 * W1[i,a] * W1[i,b]

# Particular solution
sigma0_lt, res, rank_A, s = lstsq(A, v1)
Sigma0 = np.zeros((n_in, n_in))
for (a,b), idx in lt_idx.items():
    Sigma0[a,b] = sigma0_lt[idx]
    if a != b:
        Sigma0[b,a] = sigma0_lt[idx]

# Project to PSD
eigvals, eigvecs = eigh(Sigma0)
# Set negative eigenvalues to a small positive
min_eig = 1e-6
eigvals_clipped = np.clip(eigvals, min_eig, None)
Sigma0_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

# Cholesky
L0 = cholesky(Sigma0_psd, lower=True)  # 12x12
print("L0 initial")
print("v1 error:", np.max(np.abs(np.diag(W1 @ Sigma0_psd @ W1.T) - v1)))

# Now prepare for optimization: precompute M function via interpolation? We'll just compute directly inside residual function, but we can precompute some helper.
# Let's write the residual function.

D = np.diag(1.0 / np.sqrt(v1))  # 48x48
K0 = D @ W1  # 48x12

def compute_v1_v2_from_L(L):
    # L is 12x12 lower triangular
    Sigma = L @ L.T
    v1_pred = np.diag(W1 @ Sigma @ W1.T)
    # Compute R_w
    K = K0 @ L  # 48x12
    R_w = K @ K.T  # 48x48
    # Clip R_w to avoid numerical issues
    R_w = np.clip(R_w, -0.999999, 0.999999)
    # Compute Cov_h
    Cov_h = np.zeros((n_h, n_h))
    for i in range(n_h):
        Cov_h[i,i] = g1[i]**2 * (E_relu[i] * (1 + c[i]**2) + c[i] * norm.pdf(c[i]) - E_relu[i]**2)  # variance of h_i? Actually, Var(h_i) = g1_i^2 * Var(relu_i). Let's compute directly from M with rho=1? For i=j, M(c_i, c_i, 1) = E[(w_i - c_i)_+^2]. So we can compute via formula with rho=1 limit, or use marginal variance which we already have formula. Let's use the marginal variance we derived earlier: Var_relu = E_relu * (1 + c_i**2) + c_i * phi(c_i) - E_relu**2. That's exact.
        # We'll fill diagonal separately, and off-diagonals via M.
        Cov_h[i,i] = g1[i]**2 * (E_relu[i] * (1 + c[i]**2) + c[i] * norm.pdf(c[i]) - E_relu[i]**2)
    for i in range(n_h):
        for j in range(i+1, n_h):
            rho = R_w[i,j]
            # Compute M(c_i, c_j, rho)
            ci = c[i]; cj = c[j]
            s = np.sqrt(1 - rho**2)
            if s < 1e-8:
                # handle rho ~ 1 or -1
                if rho > 0:
                    # w_i = w_j
                    cm = max(ci, cj)
                    I00 = 1 - norm.cdf(cm)
                    # I10 = E[w I(w>cm)], etc.
                    phi_cm = norm.pdf(cm)
                    I10 = phi_cm
                    I01 = phi_cm
                    # I11 = E[w^2 I(w>cm)]
                    I11 = phi_cm * cm + (1 - norm.cdf(cm))  # since E[w^2 I(w>c)] = c*phi(c) + (1-Phi(c))
                else:
                    # rho = -1: w_i = -w_j
                    # P(w_i > ci, -w_i > cj) = P(ci < w_i < -cj) if -cj > ci else 0
                    lower = ci
                    upper = -cj
                    if upper > lower:
                        I00 = norm.cdf(upper) - norm.cdf(lower)
                        # I10 = E[w I(lower < w < upper)]
                        I10 = norm.pdf(lower) - norm.pdf(upper)
                        # I01 = E[w_j I] = E[-w_i I] = -I10
                        I01 = -I10
                        # I11 = E[w_i * w_j I] = -E[w_i^2 I]
                        I11 = -(lower * norm.pdf(lower) - upper * norm.pdf(upper) + norm.cdf(upper) - norm.cdf(lower))
                    else:
                        I00 = 0.0; I10 = 0.0; I01 = 0.0; I11 = 0.0
                M_val = I11 - cj * I10 - ci * I01 + ci * cj * I00
            else:
                I00 = multivariate_normal.cdf([-ci, -cj], mean=[0,0], cov=[[1, rho], [rho, 1]])
                phi_ci = norm.pdf(ci)
                phi_cj = norm.pdf(cj)
                Phi_rho_ci_cj = norm.cdf( (rho * ci - cj) / s )
                Phi_rho_cj_ci = norm.cdf( (rho * cj - ci) / s )
                I10 = phi_ci * Phi_rho_ci_cj + rho * phi_cj * Phi_rho_cj_ci
                I01 = phi_cj * Phi_rho_cj_ci + rho * phi_ci * Phi_rho_ci_cj
                phi2 = 1/(2*np.pi*s) * np.exp( - (ci**2 - 2*rho*ci*cj + cj**2) / (2*s**2) )
                I11 = rho * I00 + rho * ci * phi_ci * Phi_rho_ci_cj + rho * cj * phi_cj * Phi_rho_cj_ci + (1 - rho**2) * phi2
                M_val = I11 - cj * I10 - ci * I01 + ci * cj * I00
            Cov_h[i,j] = g1[i] * g1[j] * (M_val - E_relu[i] * E_relu[j])
            Cov_h[j,i] = Cov_h[i,j]
    # Compute v2_pred
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v1_pred, v2_pred

def residuals(L_flat):
    L = np.zeros((n_in, n_in))
    # Fill lower triangular
    idx = 0
    for i in range(n_in):
        for j in range(i+1):
            L[i,j] = L_flat[idx]
            idx += 1
    v1_pred, v2_pred = compute_v1_v2_from_L(L)
    res1 = v1_pred - v1
    res2 = v2_pred - v2
    return np.concatenate([res1, res2])

# Test initial residuals
L_flat0 = L0[np.tril_indices(n_in)]
res0 = residuals(L_flat0)
print("Initial loss:", np.sum(res0**2))
print("Max v1 error:", np.max(np.abs(res0[:48])))
print("Max v2 error:", np.max(np.abs(res0[48:])))

# We'll now run optimization. But careful: least_squares may take many iterations. We'll set bounds? L entries can be unbounded? They can be positive/negative, but Sigma must be PSD. We'll add regularization if needed.
# Let's run with 'lm' method, but it may be slow. We'll try with 'trf' or 'dogbox' and set max_nfev=100.
# Since this is a single block, we'll run it now.
print("Starting optimization...")
import time
t0 = time.time()
result = least_squares(residuals, L_flat0, method='lm', max_nfev=200, xtol=1e-12, ftol=1e-12)
print("Optimization done in {:.1f}s".format(time.time()-t0))
print("Final loss:", result.cost)
print("Final max v1 error:", np.max(np.abs(result.fun[:48])))
print("Final max v2 error:", np.max(np.abs(result.fun[48:])))
L_opt_flat = result.x
L_opt = np.zeros((n_in, n_in))
idx = 0
for i in range(n_in):
    for j in range(i+1):
        L_opt[i,j] = L_opt_flat[idx]
        idx += 1
print("L_opt:")
print(L_opt)
# Save L_opt for later use
np.savez('/work/L_opt.npz', L_opt=L_opt)
