# WHY: Compute the optimal linear predictor of LSE from (z_i, z_j) under the
# Gaussian mixture model derived from the original weights.
import numpy as np
from scipy.stats import norm
from scipy.integrate import dblquad
import math

# 1. Estimate parameters of the generative model from original weights
fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
log_prior_20 = np.log(1/20)
log_prior_10 = np.log(1/10)

# NNLS fit for diagonal Sigma
from scipy.optimize import nnls
W2 = fc2_w**2
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)
target = P @ (fc2_b - log_prior_20)
d, _ = nnls(A, target)  # diagonal of Sigma
v = np.mean(fc2_b - log_prior_20 + 0.5 * W2 @ d)
Sigma = np.diag(d)  # 128x128
print("v:", v)
print("d nonzeros:", np.count_nonzero(d))
print("d range:", d.min(), d.max(), d.mean())

# Compute nu_i = Sigma @ w_i  (128,) for each i
nu = fc2_w @ Sigma  # (20, 128) because w_i is row vector, so nu_i = Sigma w_i = (d * w_i) element-wise?
# Actually, if Sigma is diagonal, Sigma @ w_i is element-wise d * w_i.
# But careful: w_i is shape (128,), Sigma is (128,128). So nu_i = Sigma @ w_i = d * w_i.
# So nu = fc2_w * d[np.newaxis, :]  (20,128)
nu = fc2_w * d[np.newaxis, :]  # (20,128)
print("nu norms: min, max, mean:", np.linalg.norm(nu, axis=1).min(), np.linalg.norm(nu, axis=1).max(), np.linalg.norm(nu, axis=1).mean())

# Overall mean of h: m_all = mean(nu) = d * mean(w_i) element-wise
mean_w = np.mean(fc2_w, axis=0)  # (128,)
m_all = d * mean_w  # (128,)
print("m_all norm:", np.linalg.norm(m_all))

# 2. Define function to compute moments for a bivariate normal
def bivariate_moments(mu, S):
    # mu: [mu_i, mu_j]
    # S: [[var_i, cov_ij], [cov_ij, var_j]]
    # Returns E[LSE], E[z_i*LSE], E[z_j*LSE]
    mu_i, mu_j = mu[0], mu[1]
    var_i, var_j = S[0,0], S[1,1]
    cov_ij = S[0,1]
    # Cholesky: S = L L^T
    # Use standard quadrature over 2D independent standard normals
    # Transform: z_i = mu_i + L11 * x, z_j = mu_j + L21 * x + L22 * y
    # where x,y ~ N(0,1) independent.
    L11 = np.sqrt(var_i)
    if L11 < 1e-10:
        # degenerate
        # If var_i == 0, then z_i is constant mu_i.
        # Then z_j has mean mu_j, var var_j.
        # LSE = log(exp(mu_i) + exp(z_j))
        # We can integrate over y only.
        # For simplicity, skip degenerate cases (unlikely)
        return None
    L21 = cov_ij / L11
    L22_sq = var_j - L21**2
    if L22_sq < 0:
        if L22_sq > -1e-10:
            L22_sq = 0.0
        else:
            raise ValueError("Cov matrix not positive semidefinite")
    L22 = np.sqrt(L22_sq)
    
    # Use Gauss-Hermite quadrature of order N
    N = 20
    # Get nodes and weights for standard normal
    # We'll use numpy's hermite? We can use scipy.special.hermite but easier: use np.polynomial.hermite.hermgauss
    # Actually, we can use scipy.special.roots_hermite
    from scipy.special import roots_hermite
    nodes_x, weights_x = roots_hermite(N)
    nodes_y, weights_y = roots_hermite(N)
    # nodes are for exp(-x^2) integration. To integrate f(x) * exp(-x^2/2) / sqrt(2pi), we need to scale.
    # The standard normal pdf is exp(-x^2/2)/sqrt(2pi). The Hermite quadrature with weight exp(-x^2) gives:
    # integral f(x) exp(-x^2) dx ≈ sum w_i f(x_i).
    # We want integral f(x) exp(-x^2/2)/sqrt(2pi) dx.
    # Let x = sqrt(2) * u, then exp(-x^2/2) = exp(-u^2), dx = sqrt(2) du.
    # So integral f(x) phi(x) dx = integral f(sqrt(2) u) exp(-u^2)/sqrt(pi) du.
    # So we can use the nodes scaled by sqrt(2) and weights divided by sqrt(pi).
    # Alternatively, we can use the nodes and weights for the physicist's Hermite directly.
    # We'll transform: x = sqrt(2) * nodes_x, weight = weights_x / sqrt(pi).
    x_vals = np.sqrt(2) * nodes_x
    w_x = weights_x / np.sqrt(np.pi)
    y_vals = np.sqrt(2) * nodes_y
    w_y = weights_y / np.sqrt(np.pi)
    
    # Build 2D grid
    E_lse = 0.0
    E_zi_lse = 0.0
    E_zj_lse = 0.0
    for ix in range(N):
        x = x_vals[ix]
        wx = w_x[ix]
        for iy in range(N):
            y = y_vals[iy]
            wy = w_y[iy]
            z_i = mu_i + L11 * x
            z_j = mu_j + L21 * x + L22 * y
            lse = np.log(np.exp(z_i) + np.exp(z_j))
            E_lse += lse * wx * wy
            E_zi_lse += z_i * lse * wx * wy
            E_zj_lse += z_j * lse * wx * wy
    return E_lse, E_zi_lse, E_zj_lse

# Test the function on a simple case
test_mu = np.array([0.0, 0.0])
test_S = np.array([[1.0, 0.5], [0.5, 1.0]])
m = bivariate_moments(test_mu, test_S)
print("Test moments:", m)

# 3. For each pair, compute the mixture moments and regression coefficients
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Precompute the component moments for each pair and each breed k
# For each pair (i,j), we need to loop over k=0..19
new_w = np.zeros((10, 128))
new_b = np.zeros(10)

# For efficiency, precompute mu_{i|k} = w_i^T nu_k + b_i
# nu_k is (128,), w_i is (128,). mu_{i|k} = dot(w_i, nu_k) + b_i
# Since nu_k = d * w_k, mu_{i|k} = dot(w_i, d * w_k) + b_i = sum_t w_i[t] d[t] w_k[t] + b_i
# We can compute the matrix M = fc2_w @ diag(d) @ fc2_w.T? Actually, dot(w_i, d * w_k) = sum_t d[t] w_i[t] w_k[t].
# So mu_{i|k} = (fc2_w * d[np.newaxis,:]) @ fc2_w.T? Let's compute a matrix Z_means of shape (20,20) where entry (i,k) = mu_{i|k}.
W = fc2_w  # (20,128)
D = d  # (128,)
# mu_{i|k} = sum_t D[t] * W[i,t] * W[k,t] + b_i
# So Z_means = (W * D) @ W.T + b_orig[:, np.newaxis]? Actually b_i is added for each i, so we can do:
Z_means = (W * D[np.newaxis,:]) @ W.T  # (20,20), but this gives dot(w_i, d * w_k) without b_i.
# Add b_i as a column vector: Z_means[i,k] = dot(w_i, d * w_k) + b_i
Z_means = Z_means + fc2_b[:, np.newaxis]  # (20,20)
print("Z_means shape:", Z_means.shape)
print("Z_means sample (0,:):", Z_means[0,:10])

# Also compute variances: var_i = w_i^T Sigma w_i = sum_t d[t] w_i[t]^2
variances = np.sum(W**2 * D[np.newaxis,:], axis=1)  # (20,)
print("variances:", variances[:5])
# Covariances: cov_{ij} = sum_t d[t] w_i[t] w_j[t]
# This is the same as (W * D) @ W.T without the diagonal? Actually, the matrix C = (W * D) @ W.T has diagonal = var_i? Wait, (W * D) @ W.T[i,i] = sum_t D[t] W[i,t]^2 = var_i. So the whole matrix C is the covariance matrix of z_i, z_j under the conditional distribution? Actually, Cov(z_i, z_j | k) = w_i^T Sigma w_j = sum_t d[t] w_i[t] w_j[t], which is independent of k. So the conditional covariance matrix is the same for all k, and its entries are C[i,j].
Cov_z = (W * D[np.newaxis,:]) @ W.T  # (20,20)
print("Cov_z sample:", Cov_z[:3,:3])
# Check symmetry
assert np.allclose(Cov_z, Cov_z.T)

# Now for each pair, we can compute the overall moments by averaging over k
for idx, (i,j) in enumerate(pairs):
    # Extract means for each k
    mu_i_k = Z_means[i, :]  # (20,) means of z_i for each component k
    mu_j_k = Z_means[j, :]  # (20,) means of z_j
    var_i = Cov_z[i,i]
    var_j = Cov_z[j,j]
    cov_ij = Cov_z[i,j]
    S = np.array([[var_i, cov_ij], [cov_ij, var_j]])
    
    # Compute moments for each component and average
    E_lse_total = 0.0
    E_zi_lse_total = 0.0
    E_zj_lse_total = 0.0
    E_zi_total = np.mean(mu_i_k)
    E_zj_total = np.mean(mu_j_k)
    
    for k in range(20):
        mu = np.array([mu_i_k[k], mu_j_k[k]])
        # Compute moments for this component
        mom = bivariate_moments(mu, S)
        if mom is None:
            continue
        e_lse, e_zi_lse, e_zj_lse = mom
        E_lse_total += e_lse / 20.0
        E_zi_lse_total += e_zi_lse / 20.0
        E_zj_lse_total += e_zj_lse / 20.0
    
    # Compute variances and covariances of z_i, z_j across components
    var_zi_total = var_i + np.mean((mu_i_k - E_zi_total)**2)
    var_zj_total = var_j + np.mean((mu_j_k - E_zj_total)**2)
    cov_zij_total = cov_ij + np.mean((mu_i_k - E_zi_total) * (mu_j_k - E_zj_total))
    
    # Regression coefficients
    # We want a, b such that LSE ≈ a z_i + b z_j + c
    # Cov(z, LSE) = [E[zi LSE] - E[zi]E[LSE], E[zj LSE] - E[zj]E[LSE]]
    cov_zi_lse = E_zi_lse_total - E_zi_total * E_lse_total
    cov_zj_lse = E_zj_lse_total - E_zj_total * E_lse_total
    # Var(z) matrix
    Var_z = np.array([[var_zi_total, cov_zij_total], [cov_zij_total, var_zj_total]])
    # Solve for [a,b]
    try:
        ab = np.linalg.solve(Var_z, np.array([cov_zi_lse, cov_zj_lse]))
    except np.linalg.LinAlgError:
        # Use pseudo-inverse
        ab = np.linalg.lstsq(Var_z, np.array([cov_zi_lse, cov_zj_lse]), rcond=None)[0]
    a, b = ab[0], ab[1]
    c = E_lse_total - a * E_zi_total - b * E_zj_total
    
    # New weights and bias
    w_C = a * W[i] + b * W[j]
    b_C = a * fc2_b[i] + b * fc2_b[j] + c
    new_w[idx] = w_C
    new_b[idx] = b_C
    
    # Also compute the simple average for comparison
    simple_w = (W[i] + W[j]) / 2.0
    simple_b = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
    print(f"Class {idx} ({i:2d},{j:2d}): a={a:.4f}, b={b:.4f}, c={c:.4f}, w_C norm={np.linalg.norm(w_C):.4f}, b_C={b_C:.4f}")
    print(f"  Simple: w norm={np.linalg.norm(simple_w):.4f}, b={simple_b:.4f}")

# Save this candidate
np.savez('/work/answer_gmm.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_gmm.npz")
