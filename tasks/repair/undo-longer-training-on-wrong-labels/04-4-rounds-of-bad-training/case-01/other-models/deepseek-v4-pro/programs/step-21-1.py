# WHY: Analyze the mislabel matrix M: its SVD, rank, and how it relates to W2.
import numpy as np

M = W['mislabel_matrix']
print("M:\n", M)
U_m, s_m, Vt_m = np.linalg.svd(M)
print("M singular values:", s_m)
print("M left singular vectors:\n", U_m)
print("M right singular vectors:\n", Vt_m.T)

# Also compute the projection of W2 rows onto the right singular vectors of M?
fc2_w = W['fc2_w']
# M is 12x12. We can treat W2 as a 12x128 matrix. We can right-multiply W2 by something?
# Actually, if W2_f = M^T W2_h, then W2_f lies in the column space of M^T.
# So the rows of W2_f should be in the row space of M? Let's check.
# The column space of M^T is spanned by the left singular vectors of M? Actually, M^T = V_m S_m U_m^T.
# So the rows of W2_f are linear combinations of the rows of W2_h with coefficients from M^T.
# Thus, each row of W2_f is in the span of the rows of W2_h, but also the rows of W2_f are in the column space of M^T? 
# Let's see: W2_f = M^T W2_h. The rows of W2_f are columns of W2_f^T = W2_h^T M.
# So each column of W2_f^T is a linear combination of columns of W2_h^T with coefficients from M.
# That doesn't constrain the rows.

# Let's check if the rows of W2_f are approximately in the column space of M^T.
# We can project each row onto the column space of M^T.
M_T = M.T
# Compute orthonormal basis for column space of M_T
Q, R = np.linalg.qr(M_T)
print("Q shape:", Q.shape)
# Q is 12 x rank(M)
# Project each row of W2_f onto Q and check the residual.
proj = Q @ (Q.T @ fc2_w.T)  # 12 x 128? Wait, Q is 12xr, Q.T is r x 12. fc2_w is 12x128. 
# We want to project the rows of fc2_w (each is 128-dim) onto the column space of M_T? No, the rows of fc2_w are 128-dim, the column space of M_T is in the 12-dim output space. So that's different.

# Actually, if W2_f = M^T W2_h, then the 12x128 matrix W2_f is M^T (12x12) times W2_h (12x128). So the rows of W2_f are linear combinations of the rows of W2_h with coefficients from M^T. This doesn't constrain the 128-dim vectors.

# But the logits are L = W2 h. So L = M^T W2_h h. So the 12-dim logit vector is in the column space of M^T. That means for any input, the logit vector lies in the column space of M^T. Let's check that with the source network on random inputs.
