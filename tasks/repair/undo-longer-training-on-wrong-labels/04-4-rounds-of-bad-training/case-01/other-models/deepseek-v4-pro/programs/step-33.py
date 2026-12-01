# WHY: Compute the projection onto the group-sum eigenvectors and apply a shrinkage to reduce the common mode.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
M = W['mislabel_matrix']

# Compute the eigenvectors of M M^T for the group sums.
MMT = M @ M.T
eigvals, eigvecs = np.linalg.eigh(MMT)
# Find the eigenvectors corresponding to the large eigenvalues (4) - these are the group sums.
# The eigenvalues are ascending, so the largest are at the end.
# Let's identify the indices of the two largest eigenvalues.
idx_large = np.argsort(eigvals)[-2:]  # the two 4's
v1 = eigvecs[:, idx_large[0]]
v2 = eigvecs[:, idx_large[1]]
print("v1:", v1)
print("v2:", v2)
# They should be orthogonal. Projection matrix P = v1 v1^T + v2 v2^T.
P = np.outer(v1, v1) + np.outer(v2, v2)
print("P:\n", P)

# Choose alpha: 0 means completely remove common mode, 0.5 means reduce by half.
alpha = 0.0
# New W2 and b2
W2_new = fc2_w - (1 - alpha) * (P @ fc2_w)
b2_new = fc2_b - (1 - alpha) * (P @ fc2_b)

print("Original W2 row norms:", np.linalg.norm(fc2_w, axis=1))
print("New W2 row norms:", np.linalg.norm(W2_new, axis=1))
print("Original b2:", fc2_b)
print("New b2:", b2_new)

# The change is ΔW = -(1-alpha) P @ fc2_w. This is rank 2.
# We can set U2 = I, V2 = [ΔW, Δb] (but that's rank 12). To save parameters, we can use low rank.
# For simplicity, use full rank via U2=I, V2=Δ.
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b
print("delta_W norm:", np.linalg.norm(delta_W))
print("delta_b norm:", np.linalg.norm(delta_b))

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)

# For now, keep U1, V1 zero.
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_shrink.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate to /work/answer_shrink.npz")
