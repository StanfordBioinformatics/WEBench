# WHY: Compute the W2_clean projection, and create a candidate with U2=I, V2=[alpha*W2_clean, alpha*b2_clean] to amplify within-group differences. First analyze the decomposition.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
M = W['mislabel_matrix']

# Compute projection onto within-group difference subspace
MMT = M @ M.T
eigvals, eigvecs = np.linalg.eigh(MMT)
# The zero eigenvalues are the first 6 (since eigh returns ascending)
E_zero = eigvecs[:, :6]  # eigenvectors with zero eigenvalue (within-group differences)
print("E_zero shape:", E_zero.shape)

# Project W2 columns onto this subspace
W2_clean = E_zero @ (E_zero.T @ fc2_w)  # 12x128
b2_clean = E_zero @ (E_zero.T @ fc2_b)  # 12

# The parallel part
W2_parallel = fc2_w - W2_clean
b2_parallel = fc2_b - b2_clean

# Norms
print("Original row norms:", np.linalg.norm(fc2_w, axis=1))
print("Clean row norms:", np.linalg.norm(W2_clean, axis=1))
print("Parallel row norms:", np.linalg.norm(W2_parallel, axis=1))

# If we add alpha * W2_clean, new row = W2_parallel + (1+alpha) W2_clean
alpha = 1.0
W2_new = W2_parallel + (1+alpha) * W2_clean
b2_new = b2_parallel + (1+alpha) * b2_clean
print("New row norms (alpha=1):", np.linalg.norm(W2_new, axis=1))
print("New b2:", b2_new)

# Create the edit: U2 = I, V2 = [alpha*W2_clean, alpha*b2_clean]
U2 = np.eye(12)
V2 = np.concatenate([alpha * W2_clean, alpha * b2_clean.reshape(-1, 1)], axis=1)
print("U2 shape:", U2.shape)
print("V2 shape:", V2.shape)

# U1, V1 zero
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

# Save candidate
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate to /work/answer.npz")
