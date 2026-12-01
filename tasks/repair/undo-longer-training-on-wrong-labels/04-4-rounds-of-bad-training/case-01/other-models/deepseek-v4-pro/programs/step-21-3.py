# WHY: Compute the projection of logits onto the column space of M^T.
import numpy as np

M = W['mislabel_matrix']
M_T = M.T
Q, R = np.linalg.qr(M_T)
print("M^T rank:", R.shape[1])
print("Q:\n", Q)

data = np.load('/work/pass_1.npz')
logits = data['source__outputs']
print("logits:\n", logits)

# Project each logit vector onto the column space of M^T
# logits is (3, 12)
proj = logits @ Q @ Q.T
res = logits - proj
print("residual norms:", np.linalg.norm(res, axis=1))
print("logit norms:", np.linalg.norm(logits, axis=1))
print("relative residual:", np.linalg.norm(res, axis=1) / np.linalg.norm(logits, axis=1))
