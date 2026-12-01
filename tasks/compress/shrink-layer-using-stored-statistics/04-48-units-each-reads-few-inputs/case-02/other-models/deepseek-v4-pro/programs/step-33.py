# WHY: Generate a few sample inputs from our estimated mu and Sigma_opt, save to a file for EXECUTE.
import numpy as np
from scipy.linalg import null_space

# Reconstruct Sigma_opt and mu
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# mu
mu = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]

# Reconstruct Sigma_opt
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

# We need t_opt from previous optimization. We don't have it saved across blocks.
# But we can re-run the optimization quickly (it took long, but we can load the saved t_opt from file? We didn't save it.)
# However, we saved U,V,b to /work/answer_opt.npz. That is the candidate. We can just test that candidate on some random inputs, even if not from the true distribution.
# Let's just generate some random standard normal inputs to see if the candidate runs and produces finite outputs.
np.random.seed(42)
x_test = np.random.randn(4, 12)
np.save('/work/test_inputs.npy', x_test)
print("Generated 4 test inputs.")
