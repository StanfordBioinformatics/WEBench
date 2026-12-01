# WHY: Generate 16 inputs from our estimated Sigma_opt (recomputing t_opt quickly or using t=0) and test via EXECUTE.
# Since we need t_opt to be accurate, let's quickly recompute t_opt by running a short optimization again, but we can also load the previously saved t_opt? We didn't save t_opt. 
# However, we can just use the candidate we already have and test on some inputs. Even if the inputs are not from the exact true distribution, the error should be representative.
# Let's generate inputs from the t=0 distribution for now, as a quick test.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
# mu
mu = np.linalg.lstsq(W1, m1 - b1, rcond=None)[0]
# Sigma from t=0 (we already have it from previous block)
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
t0 = np.zeros(N.shape[1])
S = S0 + N @ t0
Sigma_test = vec_to_sym(S)
eigvals = np.linalg.eigvalsh(Sigma_test)
if eigvals.min() <= 0:
    Sigma_test += np.eye(12) * (-eigvals.min() + 1e-6)
L = np.linalg.cholesky(Sigma_test)
np.random.seed(42)
x_test = np.random.randn(16, 12) @ L.T + mu
np.save('/work/test_inputs3.npy', x_test)
print("Generated 16 inputs.")
