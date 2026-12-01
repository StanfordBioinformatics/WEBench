# WHY: Compute the optimal rank-12 approximation under diagonal Cov_h assumption and the expected relative error.
import numpy as np
from scipy.stats import norm

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# Compute E[h] and Var[h] analytically (marginal, depends only on v1)
a = g1
alpha = be1 / g1
def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)
def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2
Eh = a * E_relu(alpha)
Varh = a**2 * Var_relu(alpha)

print("Eh min/max:", Eh.min(), Eh.max())
print("Varh min/max:", Varh.min(), Varh.max())
print("Any zero variance?", np.any(Varh < 1e-12))

# The true mu_h is exactly given by m2: Eh_true = W2^+ (m2 - b2)
Eh_true = np.linalg.lstsq(W2, m2 - b2, rcond=None)[0]
print("Max diff between analytic Eh and true Eh:", np.abs(Eh - Eh_true).max())

# Diagonal Cov_h
Cov_h_diag = np.diag(Varh)

# Weighted matrix for SVD
w = g2**2 / v2  # weights for each output
Dsqrt = np.diag(np.sqrt(w))
# A = Dsqrt @ W2 @ diag(sqrt(Varh))
A = Dsqrt @ W2 @ np.diag(np.sqrt(Varh))
print("A shape:", A.shape)

# SVD of A
U_A, s_A, Vt_A = np.linalg.svd(A, full_matrices=False)
print("Top 12 singular values:", s_A[:12])
print("Sum of squares of all singular values:", np.sum(s_A**2))
print("Sum of squares of top 12:", np.sum(s_A[:12]**2))
print("Sum of squares of rest:", np.sum(s_A[12:]**2))
# The Frobenius norm squared of A is the total weighted variance of the output?
# Actually, the expected squared error of the rank-12 approximation is the sum of squares of the discarded singular values.
expected_error = np.sum(s_A[12:]**2)
print("Expected weighted squared error (sum of discarded s^2):", expected_error)

# Now compute the denominator: total variance of y.
# y = g2 * (z2 - m2)/sqrt(v2) + be2.
# Since z2 = W2 h + b2, we have y = g2/sqrt(v2) * (W2 (h - Eh) + (W2 Eh + b2 - m2)) + be2.
# But by definition, m2 is the mean of z2, so W2 Eh + b2 = m2. So the mean of y is be2? Actually E[z2] = m2, so E[y] = be2.
# The variance of y is: Var(y_j) = (g2_j^2 / v2_j) * Var(z2_j) = (g2_j^2 / v2_j) * v2_j = g2_j^2.
# Wait, v2 is the variance of z2, so Var(y_j) = (g2_j^2 / v2_j) * Var(z2_j) = g2_j^2.
# So the denominator sum over j of Var(y_j) = sum(g2^2).
# But the grading denominator is sum_{n,j} (y_j(x_n) - a_j)^2 where a_j is the sample mean of y_j over the test set.
# The expected value of that denominator is (N-1) * sum_j Var(y_j) ≈ N * sum_j g2_j^2.
# The numerator is sum_{n,j} (y'_j - y_j)^2. Its expected value is N * E[||y' - y||^2].
# And E[||y' - y||^2] = sum_j (g2_j^2 / v2_j) * E[(z2'_j - z2_j)^2].
# So the expected relative error = E[||y' - y||^2] / sum_j Var(y_j).
# Our computed expected_error = || D^{1/2} (W2 - U V) Cov_h^{1/2} ||_F^2 is exactly E[|| D^{1/2} (z2' - z2) ||^2] = E[ sum_j w_j (z2'_j - z2_j)^2 ].
# And w_j = g2_j^2 / v2_j. So expected squared error in y space is exactly expected_error.
# The total variance of y is sum_j g2_j^2.
total_var_y = np.sum(g2**2)
print("Total variance of y:", total_var_y)
relative_error = expected_error / total_var_y
print("Expected relative error (diagonal Cov_h):", relative_error)
