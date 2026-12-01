# WHY: Compute the SVD of the weighted W2 and see the rank-12 approximation error.
import numpy as np

W2 = W['W2']
g2 = W['g2']
v2 = W['v2']
b2 = W['b2']
g1 = W['g1']
be1 = W['be1']
m2 = W['m2']

D = (g2**2) / v2
Dsqrt = np.sqrt(D)
M = Dsqrt[:, None] * W2  # 96x48
U_m, S_m, Vt_m = np.linalg.svd(M, full_matrices=False)
r = 12
U_r = U_m[:, :r]
S_r = S_m[:r]
Vt_r = Vt_m[:r, :]

# Construct U, V
U = (U_r / Dsqrt[:, None]) * np.sqrt(S_r)[None, :]
V = np.sqrt(S_r)[:, None] * Vt_r

error_fro = np.sum(S_m[r:]**2)
total_fro = np.sum(S_m**2)
print("Singular values of D^{1/2} W2:")
print(S_m)
print("Top 12 sum squares:", np.sum(S_r**2))
print("Error fro (weighted):", error_fro)
print("Total fro:", total_fro)
print("Fraction error in M:", error_fro / total_fro)

denom = np.sum(g2**2)
print("Sum g2^2:", denom)
rel_error_approx = error_fro / denom
print("Approx relative error (Cov(h)=I):", rel_error_approx)

# Also compute bias b to correct the mean:
# We need E[h] from marginals.
from scipy.stats import norm

def relu_mean(mu, sigma):
    if sigma == 0:
        return max(0, mu)
    alpha = mu / sigma
    return mu * norm.cdf(alpha) + sigma * norm.pdf(alpha)

Eh = np.array([relu_mean(be1[i], abs(g1[i])) for i in range(48)])
# Original b2 gives z2 = W2 h + b2, with mean m2. So m2 = W2 Eh + b2.
# For candidate: z2' = U V h + b. We want E[z2'] = E[z2] = m2 to keep the mean unchanged? Actually we want y' close to y. If we set b such that E[z2'] = m2, then the mean of y' will be be2, matching the source? Actually, y = g2*(z2-m2)/sqrt(v2) + be2. If E[z2'] = m2, then E[y'] = be2. The source y has mean be2 as well. So the error might be smaller. Let's set b to achieve E[z2'] = m2.
# z2' = U V h + b, so E[z2'] = U V Eh + b. Set b = m2 - U V Eh.
b = m2 - U @ V @ Eh
print("b computed to match mean m2.")

# Now we need to check the expected error with the true Cov(h). But we don't know Cov(h).
# However, we can compute the error under the assumption that Cov(h) is diagonal with variances from marginals.
# Let's compute the diagonal of Cov(h) from marginals.
def relu_second_moment(mu, sigma):
    if sigma == 0:
        return max(0, mu)**2
    alpha = mu / sigma
    # E[X^2] for X~N(mu, sigma^2) truncated at 0: actually it's (mu^2 + sigma^2)*Phi(alpha) + mu*sigma*phi(alpha)
    return (mu**2 + sigma**2) * norm.cdf(alpha) + mu * sigma * norm.pdf(alpha)

Eh2 = np.array([relu_second_moment(be1[i], abs(g1[i])) for i in range(48)])
Var_h = Eh2 - Eh**2
print("Var_h range:", np.min(Var_h), np.max(Var_h))

# If Cov(h) were diagonal with these variances, the expected squared error (weighted) would be:
# E[ || D^{1/2} (W2 - U V) (h - Eh) ||^2 ] = sum_i Var_h[i] * || D^{1/2} (W2 - U V)_{:,i} ||^2
# Actually, let W_diff = W2 - U V. Then the variance part error = Tr( W_diff^T D W_diff diag(Var_h) ) if Cov(h) is diagonal.
# That equals sum_i Var_h[i] * (W_diff^T D W_diff)_{ii} = sum_i Var_h[i] * sum_j D_j (W_diff)_{j,i}^2.
# We can compute this.
W_diff = W2 - U @ V
# Weighted squared error per hidden unit: for each i, sum_j D_j * W_diff[j,i]^2
weighted_per_h = np.sum(D[:, None] * W_diff**2, axis=0)  # 48
error_diag_cov = np.sum(Var_h * weighted_per_h)
print("Expected numerator with diagonal Cov(h):", error_diag_cov)
rel_error_diag = error_diag_cov / denom
print("Relative error with diagonal Cov(h):", rel_error_diag)

# Also compute the error if we use the true Cov(h) (unknown). The gate is 0.08334. Our approximate relative error with diagonal cov is about 0.019, which is well below. But the true Cov(h) might have off-diagonals that increase the error. However, the error might still be within gate if the off-diagonal contribution is not too large.
# Let's also compute the unweighted SVD of W2 for comparison.
