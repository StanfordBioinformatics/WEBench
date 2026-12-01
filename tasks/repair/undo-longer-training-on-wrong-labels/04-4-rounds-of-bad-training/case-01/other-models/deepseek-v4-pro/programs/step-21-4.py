# WHY: Check the rank of M and M^T, and project logits onto their column spaces.
import numpy as np

M = W['mislabel_matrix']
print("M:\n", M)
print("M rank:", np.linalg.matrix_rank(M))
U, s, Vt = np.linalg.svd(M)
print("s:", s)

M_T = M.T
Q, R = np.linalg.qr(M_T)
print("Q shape:", Q.shape)
print("Q:\n", Q)

# Load logits from pass_1
data = np.load('/work/pass_1.npz')
logits = data['source__outputs']
print("logits shape:", logits.shape)
print("logits:\n", logits)

# Project logits onto column space of M^T (which is row space of M)
# logits is 3x12, we project each row onto the subspace spanned by columns of M^T
proj = (logits @ Q) @ Q.T  # (3, r) @ (r, 12) = (3, 12)
res = logits - proj
print("residual norm per sample:", np.linalg.norm(res, axis=1))
print("relative residual:", np.linalg.norm(res, axis=1) / np.linalg.norm(logits, axis=1))
