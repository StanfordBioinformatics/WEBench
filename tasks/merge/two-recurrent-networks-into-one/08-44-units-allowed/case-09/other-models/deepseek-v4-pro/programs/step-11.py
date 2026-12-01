# WHY: Check correlation between A and B states to see if there is a shared low-dimensional structure.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)

# Compute cross-covariance
A_c = A_state - A_state.mean(axis=0, keepdims=True)
B_c = B_state - B_state.mean(axis=0, keepdims=True)
cross_cov = A_c.T @ B_c / (A_c.shape[0] - 1)
U, s, Vt = np.linalg.svd(cross_cov, full_matrices=False)
print("Canonical correlations (top 10):", s[:10])

# Also compute the combined state PCA
combined = np.concatenate([A_state, B_state], axis=1)  # (1024, 128)
combined_c = combined - combined.mean(axis=0, keepdims=True)
Uc, sc, Vtc = np.linalg.svd(combined_c, full_matrices=False)
print("Combined state singular values (top 20):", sc[:20])
cum_c = np.cumsum(sc**2) / np.sum(sc**2)
for th in [0.9, 0.95, 0.99, 0.999]:
    d = np.searchsorted(cum_c, th) + 1
    print(f"Combined dim for {th}: {d}")
