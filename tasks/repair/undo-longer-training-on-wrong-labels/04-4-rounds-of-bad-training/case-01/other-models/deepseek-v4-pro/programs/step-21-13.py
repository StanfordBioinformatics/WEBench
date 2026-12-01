# WHY: Compute the rank of M and its pseudoinverse to understand the noise structure.
import numpy as np
M = W['mislabel_matrix']
print("M rank:", np.linalg.matrix_rank(M))
U, s, Vt = np.linalg.svd(M)
print("s:", s)
# The non-zero singular values correspond to the 6 independent directions.
# The change in the head might be confined to these 6 directions in the output space.
# Since we have rank-12 edit, we can definitely correct a rank-6 change.

# Let's look at the SVD of W2_f. Its left singular vectors U_w2 (12x12). We can see how much of W2_f lies in the column space of M^T.
M_T = M.T
Q, R = np.linalg.qr(M_T)
print("Q shape:", Q.shape)  # 12 x 6
# Project each row of W2_f onto the column space of M_T? No, the column space of M_T is in the 12-dim output space. The rows of W2_f are 128-dim. So that's different.

# But the logits L = W2_f h are in the column space of M_T if the model W2_f = M^T W2_h holds. Let's check the logits from earlier: we projected them onto Q and the residual was not zero. So the logits are not exactly in that subspace.

# Let's compute the component of W2_f that is in the column space of M_T? W2_f is 12x128. We can't project the rows onto the column space of M_T because the dimensions don't match. But we can project the columns? No.

# The relation W2_f = M^T W2_h means that the 128 columns of W2_f (each 12-dim) are linear combinations of the columns of M^T. So each column of W2_f lies in the column space of M_T. Let's check that: for each column j (128-dim? No, each column is 12-dim), we can project onto Q and check the residual.
fc2_w = W['fc2_w']
# fc2_w is 12x128. So each of the 128 columns is a 12-dim vector.
residuals = []
for j in range(128):
    col = fc2_w[:, j]
    proj = Q @ (Q.T @ col)
    res = col - proj
    residuals.append(np.linalg.norm(res))
print("mean residual norm:", np.mean(residuals))
print("max residual norm:", np.max(residuals))
print("mean column norm:", np.mean(np.linalg.norm(fc2_w, axis=0)))
# If the residuals are small, then W2_f ≈ M^T * something. Let's see.
