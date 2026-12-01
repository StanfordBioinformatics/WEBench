# WHY: Explore the eigendecomposition of M M^T to identify noise subspace, and project W2 columns onto its orthogonal complement.
import numpy as np

M = W['mislabel_matrix']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# M M^T
MMT = M @ M.T
print("M M^T:\n", MMT)
eigvals, eigvecs = np.linalg.eigh(MMT)
print("eigenvalues:", eigvals)
print("eigenvectors:\n", eigvecs)

# The non-zero eigenvalues correspond to the affected subspace.
# There are 6 non-zero eigenvalues? Let's see.
rank = np.sum(eigvals > 1e-10)
print("rank:", rank)
# The eigenvectors with large eigenvalues form the noise subspace.
# Actually, the eigenvectors with non-zero eigenvalues span the space of classes that are involved in the mislabeling.
# We want to remove the component of W2 that lies in this subspace? Or keep only the component orthogonal to it?
# Let's project each column of W2 onto the orthogonal complement.
E = eigvecs[:, rank:]  # eigenvectors with zero eigenvalues? Wait, eigh returns ascending.
# Actually, the non-zero eigenvalues are the larger ones. The zero eigenvalues are the smallest.
# Let's get the eigenvectors for the zero eigenvalues (the unaffected subspace).
E_zero = eigvecs[:, :12-rank]  # those with zero eigenvalues (if any). But there are 12-6=6 zero eigenvalues.
print("E_zero shape:", E_zero.shape)
# The columns of E_zero span the subspace of classes that are not affected by the mislabeling? Not exactly; they are the orthogonal complement of the noise subspace.
# If we project W2 columns onto E_zero, we get the part of W2 that is "clean".
# Let's do that: for each column c (12-dim), project onto E_zero: c_clean = E_zero @ (E_zero.T @ c).
# Then reconstruct W2_clean.
E_zero_T = E_zero.T  # 6x12
W2_clean = np.zeros_like(fc2_w)
for j in range(128):
    col = fc2_w[:, j]
    col_clean = E_zero @ (E_zero_T @ col)
    W2_clean[:, j] = col_clean
# Also for bias
b2_clean = E_zero @ (E_zero_T @ fc2_b)

print("W2_clean row norms:", np.linalg.norm(W2_clean, axis=1))
print("b2_clean:", b2_clean)

# Compare with original
print("Original W2 row norms:", np.linalg.norm(fc2_w, axis=1))
print("Original b2:", fc2_b)
