# WHY: Compute the weighted SVD with marginal variances of h to see the error under diagonal Cov(h) assumption.
import numpy as np
from scipy.stats import norm

def relu_mean(mu, sigma):
    if sigma == 0:
        return max(0, mu)
    alpha = mu / sigma
    return mu * norm.cdf(alpha) + sigma * norm.pdf(alpha)

def relu_second_moment(mu, sigma):
    if sigma == 0:
        return max(0, mu)**2
    alpha = mu / sigma
    return (mu**2 + sigma**2) * norm.cdf(alpha) + mu * sigma * norm.pdf(alpha)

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

D = (g2**2) / v2
Eh = np.array([relu_mean(be1[i], abs(g1[i])) for i in range(48)])
Eh2 = np.array([relu_second_moment(be1[i], abs(g1[i])) for i in range(48)])
Var_h = Eh2 - Eh**2
sqrt_Var_h = np.sqrt(Var_h)

M = (D[:, None]**0.5) * W2 * sqrt_Var_h[None, :]
U_m, S_m, Vt_m = np.linalg.svd(M, full_matrices=False)
r = 12
error_fro = np.sum(S_m[r:]**2)
total_fro = np.sum(S_m**2)
print("Singular values of D^{1/2} W2 diag(sqrt(Var_h)):")
print(S_m)
print("Sum of squares of top 12:", np.sum(S_m[:r]**2))
print("Error sum squares (tail):", error_fro)
print("Total sum squares:", total_fro)
print("Relative error (weighted by diag(Var_h)):", error_fro / total_fro)
print("Expected numerator (diagonal cov):", error_fro)
print("Sum g2^2:", np.sum(g2**2))
print("Relative to sum g2^2:", error_fro / np.sum(g2**2))
