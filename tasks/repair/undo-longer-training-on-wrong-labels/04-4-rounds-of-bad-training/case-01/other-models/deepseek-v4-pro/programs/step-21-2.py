# WHY: Check if the logits from the source network lie in the column space of M^T.
import numpy as np

M = W['mislabel_matrix']
M_T = M.T
Q, R = np.linalg.qr(M_T)
print("M^T column space orthonormal basis Q:\n", Q)
print("Q shape:", Q.shape)

# We have logits from previous EXECUTE pass? We can load the pass_1.npz.
data = np.load('/work/pass_1.npz')
logits = data['source__outputs']
print("logits shape:", logits.shape)
print("logits:\n", logits)

# Project logits onto column space of M^T
proj = logits @ Q @ Q.T  # since logits is 3x12, Q is 12xr, Q Q^T is 12x12 projection matrix
residual = logits - proj
print("residual norm per sample:", np.linalg.norm(residual, axis=1))
print("logits norm per sample:", np.linalg.norm(logits, axis=1))
