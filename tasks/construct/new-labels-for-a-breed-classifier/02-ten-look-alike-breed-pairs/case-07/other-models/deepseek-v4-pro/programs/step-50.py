# WHY: Compute the optimal linear predictor of LSE from the full set of 20 z's
# under the fitted Gaussian mixture model, for each new class.
import numpy as np
from scipy.special import roots_hermite
import math

# Load original weights
fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
log_prior_20 = np.log(1/20)

# Fit diagonal Sigma D and v using NNLS (same as before)
from scipy.optimize import nnls
W2 = fc2_w**2
n = 20
P = np.eye(n) - np.ones((n,n))/n
A = P @ (-0.5 * W2)
target = P @ (fc2_b - log_prior_20)
d, _ = nnls(A, target)
v = np.mean(fc2_b - log_prior_20 + 0.5 * W2 @ d)
D = np.diag(d)
print("d nonzeros:", np.count_nonzero(d))

# Compute means of z given each breed k: mu_z_{i|k} = w_i^T D w_k + b_i
# Since b_i = -0.5 w_i^T D w_i + log_prior + v, we have:
# mu_z_{i|k} = w_i^T D w_k - 0.5 w_i^T D w_i + log_prior + v
W = fc2_w
WD = W * d[np.newaxis, :]  # (20,128) = W * D
# mu_z_{i|k} = sum_t WD[i,t] W[k,t] - 0.5 sum_t WD[i,t] W[i,t] + log_prior + v
mu_z = np.zeros((20,20))
for i in range(20):
    for k in range(20):
        mu_z[i,k] = np.dot(WD[i], W[k]) - 0.5 * np.dot(WD[i], W[i]) + log_prior_20 + v

# Covariance of z: Cov_z = W D W^T
Cov_z = WD @ W.T  # (20,20)

# Overall mean of z: E[z] = (1/20) sum_k mu_z[:,k]
Ez = np.mean(mu_z, axis=1)  # (20,)

# Overall covariance of z: Var(z) = Cov_z + covariance of means across classes
# Var(z) = Cov_z + (1/20) sum_k (mu_z[:,k] - Ez)(mu_z[:,k] - Ez)^T
mean_outer = np.mean(mu_z[:, :, np.newaxis] * mu_z[:, np.newaxis, :], axis=0)  # (20,20)
Var_z = Cov_z + mean_outer - np.outer(Ez, Ez)

# For numerical integration of bivariate normal moments, we'll use Gauss-Hermite quadrature
def bivariate_moments_given_k(mu_i, mu_j, var_i, var_j, cov_ij):
    # Returns E[LSE], E[z_i * LSE], E[z_j * LSE] for the given bivariate normal
    L11 = np.sqrt(var_i)
    if L11 < 1e-10:
        # degenerate: z_i constant
        # LSE = log(exp(mu_i) + exp(z_j))
        # z_j ~ N(mu_j, var_j)
        # We can integrate over z_j only.
        N = 20
        nodes, weights = roots_hermite(N)
        x_vals = np.sqrt(2) * nodes
        w = weights / np.sqrt(np.pi)
        E_lse = 0.0
        E_zi_lse = mu_i * 0.0  # will add later
        E_zj_lse = 0.0
        for iy in range(N):
            z_j = mu_j + np.sqrt(var_j) * x_vals[iy]
            lse = np.log(np.exp(mu_i) + np.exp(z_j))
            E_lse += lse * w[iy]
            E_zi_lse += mu_i * lse * w[iy]
            E_zj_lse += z_j * lse * w[iy]
        return E_lse, E_zi_lse, E_zj_lse
    L21 = cov_ij / L11
    L22_sq = var_j - L21**2
    if L22_sq < 0:
        if L22_sq > -1e-10:
            L22_sq = 0.0
        else:
            raise ValueError
    L22 = np.sqrt(L22_sq)
    N = 20
    nodes_x, weights_x = roots_hermite(N)
    nodes_y, weights_y = roots_hermite(N)
    x_vals = np.sqrt(2) * nodes_x
    w_x = weights_x / np.sqrt(np.pi)
    y_vals = np.sqrt(2) * nodes_y
    w_y = weights_y / np.sqrt(np.pi)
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

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

new_w = np.zeros((10, 128))
new_b = np.zeros(10)

for c_idx, (i,j) in enumerate(pairs):
    # For each component k, compute moments of LSE_c, and cross-moments with all z_l
    E_lse_total = 0.0
    E_lse_z = np.zeros(20)  # E[LSE * z_l]
    E_z = np.zeros(20)  # already have Ez overall, but we need per-component for covariance? Actually we can compute E[LSE * z_l] directly.
    
    for k in range(20):
        # Mean of z_i, z_j for this component
        mu_i = mu_z[i, k]
        mu_j = mu_z[j, k]
        var_i = Cov_z[i, i]
        var_j = Cov_z[j, j]
        cov_ij = Cov_z[i, j]
        # Bivariate moments for this component
        e_lse, e_zi_lse, e_zj_lse = bivariate_moments_given_k(mu_i, mu_j, var_i, var_j, cov_ij)
        E_lse_total += e_lse / 20.0
        E_lse_z[i] += e_zi_lse / 20.0
        E_lse_z[j] += e_zj_lse / 20.0
        # For other z_l (l != i,j), we use the conditional expectation
        # We need E[LSE * z_l | k]. Since (z_i, z_j, z_l) is jointly normal,
        # we can express z_l = alpha_l + beta_{l,i} z_i + beta_{l,j} z_j + error, where error is independent of (z_i, z_j).
        # Then E[LSE * z_l | k] = alpha_l * E[LSE] + beta_{l,i} * E[LSE * z_i] + beta_{l,j} * E[LSE * z_j].
        # We can compute beta by regressing z_l on z_i, z_j using the joint covariance of (z_i, z_j, z_l) which is the same across k.
        # We'll do that outside the loop over k to avoid repeated computation.
    # But we need to compute the coefficients for each l != i,j.
    # We'll do that after the loop over k, because the betas don't depend on k.
    # Actually, we can compute E[LSE * z_l] by summing over k: 
    # E[LSE * z_l] = (1/20) sum_k E[LSE * z_l | k].
    # We can compute E[LSE * z_l | k] using the formula above.
    # Let's first compute the regression coefficients for each l.
    # We need the joint covariance of (z_i, z_j, z_l). The covariance matrix is Cov_z, which is constant.
    # For each l, we can compute the linear regression of z_l on z_i, z_j.
    # We'll do this for all l != i,j.
    
    # Compute the regression coefficients for all l (including i,j, but for those we already have direct moments)
    # We'll just compute all using the same method for consistency.
    # Actually, we can compute E[LSE * z_l] directly by 3D integration? That's heavy.
    # Use the property: For any l, E[LSE * z_l | k] = E[ LSE * E[z_l | z_i, z_j] | k ] because error is independent of (z_i, z_j) and LSE is a function of (z_i, z_j). And E[z_l | z_i, z_j] = mu_{l|k} + something? Actually, the conditional mean of z_l given z_i, z_j in a multivariate normal is linear in z_i, z_j with coefficients that do NOT depend on the mean (i.e., are the same for all k). The formula: E[z_l | z_i, z_j] = E[z_l] + [Cov(z_l, z_i), Cov(z_l, z_j)] @ inv(Cov(zi,zj)) @ ([zi, zj] - [E[zi], E[zj]]). Here the covariances are the unconditional ones? Actually, since the covariance matrix is the same for all k, the regression coefficients are based on the unconditional covariance matrix. But the means E[zi] etc are the conditional means given k? Wait, inside the conditional given k, the distribution of (z_i, z_j, z_l) is multivariate normal with mean mu_{z|k} and covariance Cov_z. The conditional expectation of z_l given z_i, z_j is:
    # E[z_l | z_i, z_j, k] = mu_{l|k} + [Cov(z_l, z_i), Cov(z_l, z_j)] @ inv([[var_i, cov_ij],[cov_ij, var_j]]) @ ([z_i, z_j] - [mu_{i|k}, mu_{j|k}]).
    # So the coefficients on z_i, z_j are the same for all k, but there is an intercept that depends on k.
    # So we can write E[z_l | z_i, z_j, k] = a_{l} + b_{l,i} z_i + b_{l,j} z_j, where b_{l,i}, b_{l,j} are independent of k, and a_{l} depends on k.
    # Then E[LSE * z_l | k] = a_{l}(k) * E[LSE | k] + b_{l,i} * E[LSE * z_i | k] + b_{l,j} * E[LSE * z_j | k].
    # So we can compute E[LSE * z_l] by averaging over k.
    
    # Let's compute the b coefficients for all l.
    # Covariance matrix of the pair
    S_pair = np.array([[Cov_z[i,i], Cov_z[i,j]], [Cov_z[j,i], Cov_z[j,j]]])
    S_pair_inv = np.linalg.inv(S_pair)
    # For each l, compute b_l = [Cov(z_l, z_i), Cov(z_l, z_j)] @ S_pair_inv
    b_l = np.zeros((20, 2))
    for l in range(20):
        cov_l_pair = np.array([Cov_z[l, i], Cov_z[l, j]])
        b_l[l] = cov_l_pair @ S_pair_inv
    
    # Now compute moments for each k
    E_lse_total = 0.0
    E_lse_z = np.zeros(20)
    for k in range(20):
        mu_i_k = mu_z[i, k]
        mu_j_k = mu_z[j, k]
        # Bivariate moments for this k
        e_lse, e_zi_lse, e_zj_lse = bivariate_moments_given_k(mu_i_k, mu_j_k, var_i, var_j, cov_ij)
        E_lse_total += e_lse / 20.0
        E_lse_z[i] += e_zi_lse / 20.0
        E_lse_z[j] += e_zj_lse / 20.0
        # For other l, compute using the formula
        # a_{l}(k) = mu_{l|k} - b_{l,i} * mu_{i|k} - b_{l,j} * mu_{j|k}
        # Actually, the conditional expectation is: E[z_l | z_i, z_j, k] = mu_{l|k} + b_{l,i} (z_i - mu_{i|k}) + b_{l,j} (z_j - mu_{j|k}).
        # So a_{l}(k) = mu_{l|k} - b_{l,i} mu_{i|k} - b_{l,j} mu_{j|k}.
        # Then E[LSE * z_l | k] = a_{l}(k) * E[LSE | k] + b_{l,i} * E[LSE * z_i | k] + b_{l,j} * E[LSE * z_j | k].
        # So we can compute for each l != i,j:
        for l in range(20):
            if l == i or l == j:
                continue
            a_lk = mu_z[l, k] - b_l[l,0] * mu_i_k - b_l[l,1] * mu_j_k
            E_lse_z[l] += (a_lk * e_lse + b_l[l,0] * e_zi_lse + b_l[l,1] * e_zj_lse) / 20.0
    
    # Now we have E[LSE] and E[LSE * z_l]
    # Compute Cov(LSE, z_l) = E[LSE * z_l] - E[LSE] * E[z_l]
    Cov_lse_z = E_lse_z - E_lse_total * Ez
    
    # Solve for beta: Var(z) beta = Cov_lse_z
    # Add small regularization for numerical stability
    Var_z_reg = Var_z + 1e-10 * np.eye(20)
    beta = np.linalg.solve(Var_z_reg, Cov_lse_z)
    
    # gamma = E[LSE] - beta^T E[z]
    gamma = E_lse_total - np.dot(beta, Ez)
    
    # New weights and bias
    w_c = np.sum(beta[:, np.newaxis] * W, axis=0)  # (128,)
    b_c = np.dot(beta, fc2_b) + gamma
    
    new_w[c_idx] = w_c
    new_b[c_idx] = b_c
    
    print(f"Class {c_idx}: beta sum={np.sum(beta):.4f}, w_c norm={np.linalg.norm(w_c):.4f}, b_c={b_c:.4f}")

# Save this candidate
np.savez('/work/answer_full.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_full.npz")
