# WHY: Compute the optimal linear approximation (LMMSE) of log-sum-exp for each pair
# under the assumption h' ~ N(0, I), where h' = h - m, and m is the point where all
# original logits are equal.
import numpy as np
from scipy.integrate import dblquad

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

# Step 1: Find m such that all w_i^T m + b_i are equal.
# Solve w_i^T m = C - b_i. We set C = mean(b_i)? Actually we want all equal.
# We'll solve for m that minimizes variance of w_i^T m + b_i, or just pick one.
# We found earlier that there exists m with zero residual. Let's recompute with minimum norm.
log_pi = np.log(1/20)
# We want w_i^T m + b_i = log_pi - K for some K.
# So w_i^T m + K = log_pi - b_i.
t = log_pi - fc2_b
A = np.hstack([fc2_w, np.ones((20,1))])
x, _, _, _ = np.linalg.lstsq(A, t, rcond=None)
m = x[:128]
K = x[128]
c = log_pi - K  # the common logit at h=m
print(f"m norm: {np.linalg.norm(m):.6f}")
print(f"K: {K:.6f}")
print(f"c (common logit at m): {c:.6f}")

# Check that all w_i^T m + b_i equal c
z_at_m = fc2_w @ m + fc2_b
print("z at m min/max:", z_at_m.min(), z_at_m.max(), "std:", z_at_m.std())

# Now define pairs
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# For each pair, we'll compute the LMMSE coefficients under h' ~ N(0, I)
# where h' = h - m.
# For a pair (i,j), define z_i' = w_i^T h', z_j' = w_j^T h'.
# They are bivariate normal with mean 0, variances v_i = ||w_i||^2, v_j = ||w_j||^2, covariance c_ij = w_i^T w_j.
# We need E[LSE0], E[z_i' * LSE0], E[z_j' * LSE0], where LSE0 = log(exp(z_i') + exp(z_j')).
# We'll use numerical integration.

def moments_lse(sigma_i, sigma_j, cov_ij):
    # Compute E[LSE0], E[z_i*LSE0], E[z_j*LSE0] for bivariate normal (0, Sigma)
    # Sigma = [[sigma_i^2, cov_ij], [cov_ij, sigma_j^2]]
    # We'll use integration over z_i and z_j.
    # To avoid numerical issues, we can use the fact that the integrand is concentrated.
    # We'll use dblquad.
    var_i = sigma_i**2
    var_j = sigma_j**2
    det = var_i * var_j - cov_ij**2
    if det <= 0:
        # degenerate case, handle separately
        pass
    inv_var_i = var_j / det
    inv_var_j = var_i / det
    inv_cov = -cov_ij / det
    # pdf = 1/(2π sqrt(det)) exp(-0.5 (z_i^2 inv_var_i + z_j^2 inv_var_j + 2 z_i z_j inv_cov))
    # We'll integrate over a grid. Since the function is smooth, we can use fixed integration limits.
    # The standard deviation of z_i is sigma_i. We'll integrate from -8*sigma_i to 8*sigma_i.
    import math
    norm = 1.0 / (2 * math.pi * math.sqrt(det))
    
    def integrand(z_j, z_i):
        # z_i and z_j are scalars
        z_i = np.asarray(z_i)
        z_j = np.asarray(z_j)
        pdf_val = norm * np.exp(-0.5 * (z_i**2 * inv_var_i + z_j**2 * inv_var_j + 2 * z_i * z_j * inv_cov))
        lse0 = np.log(np.exp(z_i) + np.exp(z_j))
        return pdf_val * lse0
    
    def integrand_zi(z_j, z_i):
        pdf_val = norm * np.exp(-0.5 * (z_i**2 * inv_var_i + z_j**2 * inv_var_j + 2 * z_i * z_j * inv_cov))
        lse0 = np.log(np.exp(z_i) + np.exp(z_j))
        return pdf_val * z_i * lse0
    
    def integrand_zj(z_j, z_i):
        pdf_val = norm * np.exp(-0.5 * (z_i**2 * inv_var_i + z_j**2 * inv_var_j + 2 * z_i * z_j * inv_cov))
        lse0 = np.log(np.exp(z_i) + np.exp(z_j))
        return pdf_val * z_j * lse0
    
    # integration limits
    limit_i = max(8 * sigma_i, 10)
    limit_j = max(8 * sigma_j, 10)
    
    # Use dblquad with lambda to handle order
    exp_lse, err1 = dblquad(lambda zj, zi: integrand(zj, zi), -limit_i, limit_i, lambda zi: -limit_j, lambda zi: limit_j, epsabs=1e-6, epsrel=1e-6)
    exp_zi_lse, err2 = dblquad(lambda zj, zi: integrand_zi(zj, zi), -limit_i, limit_i, lambda zi: -limit_j, lambda zi: limit_j, epsabs=1e-6, epsrel=1e-6)
    exp_zj_lse, err3 = dblquad(lambda zj, zi: integrand_zj(zj, zi), -limit_i, limit_i, lambda zi: -limit_j, lambda zi: limit_j, epsabs=1e-6, epsrel=1e-6)
    return exp_lse, exp_zi_lse, exp_zj_lse

new_w = np.zeros((10, 128))
new_b = np.zeros(10)

for idx, (i, j) in enumerate(pairs):
    wi = fc2_w[i]
    wj = fc2_w[j]
    sigma_i = np.linalg.norm(wi)
    sigma_j = np.linalg.norm(wj)
    cov_ij = np.dot(wi, wj)
    # Compute moments
    E_lse0, E_zi_lse0, E_zj_lse0 = moments_lse(sigma_i, sigma_j, cov_ij)
    print(f"Pair ({i},{j}): E[LSE0]={E_lse0:.4f}, E[zi*LSE0]={E_zi_lse0:.4f}, E[zj*LSE0]={E_zj_lse0:.4f}")
    # Covariance matrix of (zi, zj)
    S = np.array([[sigma_i**2, cov_ij], [cov_ij, sigma_j**2]])
    # Covariance between (zi, zj) and LSE0
    cov_lse = np.array([E_zi_lse0 - 0 * E_lse0, E_zj_lse0 - 0 * E_lse0])  # since means are 0
    # Solve for alpha, beta: S @ [alpha, beta] = cov_lse
    alpha_beta = np.linalg.solve(S, cov_lse)
    alpha, beta = alpha_beta[0], alpha_beta[1]
    # d0 = E[LSE0] - alpha*0 - beta*0 = E_lse0
    d0 = E_lse0
    # v_C = alpha wi + beta wj
    v_C = alpha * wi + beta * wj
    # Bias for h: new_b = d0 + c - v_C^T m
    b_C = d0 + c - np.dot(v_C, m)
    new_w[idx] = v_C
    new_b[idx] = b_C
    print(f"  alpha={alpha:.4f}, beta={beta:.4f}, v_C norm={np.linalg.norm(v_C):.4f}, b_C={b_C:.4f}")
    # Compare with simple average: v_simple = (wi+wj)/2, b_simple = c + log(2) - v_simple^T m
    v_simple = (wi + wj) / 2.0
    b_simple = c + np.log(2) - np.dot(v_simple, m)
    print(f"  Simple: v norm={np.linalg.norm(v_simple):.4f}, b_simple={b_simple:.4f}")

# Save this candidate
np.savez('/work/answer_lmmse.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_lmmse.npz")
