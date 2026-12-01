# WHY: Check if the columns of W2_f lie in the column space of M^T.
import numpy as np
fc2_w = W['fc2_w']
M = W['mislabel_matrix']
M_T = M.T
Q, R = np.linalg.qr(M_T)
print("Q shape:", Q.shape)
# For each column of fc2_w (12-dim), project onto Q.
cols = fc2_w.T  # 128 x 12
proj = (cols @ Q) @ Q.T  # 128 x 12
res = cols - proj
res_norms = np.linalg.norm(res, axis=1)
col_norms = np.linalg.norm(cols, axis=1)
print("mean residual norm:", np.mean(res_norms))
print("mean column norm:", np.mean(col_norms))
print("mean relative residual:", np.mean(res_norms / col_norms))
# If this is small, then W2_f is approximately M^T * something.
# If so, we can estimate the "something" as W2_h = M_pinv @ W2_f? But M_pinv is 12x12, so that would give a 12x128 matrix.
# Let's compute that and see if it looks reasonable.
