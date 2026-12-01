# WHY: Generate a few test inputs from our estimated distribution to verify candidate vs source via EXECUTE.
import numpy as np
from scipy.linalg import null_space, sqrtm

# Reconstruct mu and Sigma_opt quickly
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# mu
mu = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]

# Particular Sigma and nullspace
idx = np.triu_indices(12)
A_mat = np.zeros((48, 78))
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A_mat[i, k] = W1[i, p] * W1[i, q]
        else:
            A_mat[i, k] = 2 * W1[i, p] * W1[i, q]
S0, _, _, _ = np.linalg.lstsq(A_mat, v1, rcond=None)

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

N = null_space(A_mat)

# We need t_opt. Since we didn't save it, we can run a quick optimization to get a t that matches v2 reasonably.
# But we can also just use t=0 for a rough test. However, to get accurate expected error, we need the true t.
# Let's run a quick L-BFGS-B for 50 iterations to get a decent t.
# We'll do that in a separate block if needed. But we can also use the previously saved candidate which implicitly used t_opt. 
# For generating inputs, we need Sigma_opt to be the one we used for U,V. Since our U,V were built using Cov_h from that Sigma_opt, to test we should use the same Sigma_opt. But we don't have t_opt. 
# Instead, we can just test with t=0 to see if the candidate runs and outputs are reasonable. The error might be larger but still finite.
# Let's just test with t=0 for a quick sanity check.
t0 = np.zeros(N.shape[1])
S = S0 + N @ t0
Sigma_test = vec_to_sym(S)
# Ensure PSD
eigvals = np.linalg.eigvalsh(Sigma_test)
print("Min eig of Sigma_test:", eigvals.min())
if eigvals.min() <= 0:
    # Regularize
    Sigma_test += np.eye(12) * (-eigvals.min() + 1e-6)

# Generate 4 samples
np.random.seed(123)
L_sigma = np.linalg.cholesky(Sigma_test)
x_test = np.random.randn(4, 12) @ L_sigma.T + mu
np.save('/work/test_inputs2.npy', x_test)
print("Generated 4 inputs from estimated distribution (t=0).")
