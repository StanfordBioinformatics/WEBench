# WHY: If W2_f ≈ M^T W2_h, then we can estimate W2_h by W2_h ≈ M_pinv @ W2_f? 
# Actually, if W2_f = M^T W2_h, then multiplying by M_pinv gives M_pinv M^T W2_h, which is not necessarily W2_h.
# Let's derive: We have W2_f = M^T W2_h. We want W2_h. Since M is 12x12, M^T is 12x12. The least-squares solution for W2_h given W2_f is W2_h = (M M^T)^{-1} M W2_f if M M^T is invertible? But M is not full rank.
# Actually, we can solve for each column: W2_f[:,j] = M^T W2_h[:,j]. This is a linear system. Since M^T has rank 6, there are many solutions. We can take the minimum-norm solution: W2_h[:,j] = (M^T)^+ W2_f[:,j] = M_pinv^T W2_f[:,j]? 
# The pseudoinverse of M^T is (M_pinv)^T? Let's check.
import numpy as np
M = W['mislabel_matrix']
M_pinv = np.linalg.pinv(M)
print("M_pinv:\n", M_pinv)
# M_pinv is 12x12. (M^T)^+ = (M_pinv)^T? 
# Let's test: M^T @ (M_pinv)^T = (M_pinv @ M)^T = something.
# Actually, the minimum-norm least-squares solution to M^T x = b is x = (M^T)^+ b.
# We can compute (M^T)^+ and apply to each column of W2_f.
MT_pinv = np.linalg.pinv(M.T)
print("MT_pinv:\n", MT_pinv)
# This is 12x12. Then W2_h_est = MT_pinv @ fc2_w? No, dimensions: MT_pinv is 12x12, fc2_w is 12x128. So MT_pinv @ fc2_w would be 12x128. That would give an estimate of W2_h.
W2_h_est = MT_pinv @ fc2_w
print("W2_h_est shape:", W2_h_est.shape)
print("W2_h_est row norms:", np.linalg.norm(W2_h_est, axis=1))
# This gives a matrix where rows for the affected non-target classes are zero? Let's see.
