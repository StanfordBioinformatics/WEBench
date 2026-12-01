# WHY: Print the M matrix and b' from the M-LP candidate to understand its structure.
import numpy as np

data = np.load('/work/answer_M_lp.npz')
new_w = data['new_fc2_w']  # (20,128)
new_b = data['new_fc2_b']  # (20,)

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)

# Compute M such that new_w = M @ fc2_w, approximately.
# Since new_w is (20,128) and fc2_w is (20,128), M must be (20,20).
# Solve least squares: M = new_w @ pinv(fc2_w)
# But fc2_w is 20x128, rank at most 20.
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
# fc2_w = U @ diag(s) @ Vt, where U is 20x20 orthogonal, Vt is 20x128.
# pinv(fc2_w) = Vt.T @ diag(1/s) @ U.T
# So M = new_w @ Vt.T @ diag(1/s) @ U.T
# But new_w might have components outside the row space of fc2_w. We can project.
M_est = new_w @ Vt.T @ np.diag(1/s) @ U.T
print("Estimated M shape:", M_est.shape)
print("M:")
for i in range(20):
    print(f"  row {i}: {M_est[i]}")

# Also compute b' - M @ b
b_contrib = M_est @ fc2_b
print("b' - M b:", new_b - b_contrib)
print("new_b:", new_b)
print("M b:", b_contrib)

# Check reconstruction error
reconstructed_w = M_est @ fc2_w
print("Reconstruction error:", np.linalg.norm(new_w - reconstructed_w))
