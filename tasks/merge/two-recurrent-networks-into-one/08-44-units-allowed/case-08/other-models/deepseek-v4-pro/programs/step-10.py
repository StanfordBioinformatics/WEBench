# WHY: Analyze the states and outputs from the first pass
import numpy as np

data = np.load('/work/pass_1.npz')
print("Keys:", list(data.keys()))
A_outputs = data['A__outputs']  # (8, 256, 4)
A_state = data['A__state']      # (8, 256, 64)
B_outputs = data['B__outputs']
B_state = data['B__state']

print("A outputs shape:", A_outputs.shape)
print("A state shape:", A_state.shape)

# Check the covariance of hidden states across time and sequences
# Flatten to (n*T, H)
A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)

# Compute PCA of the combined hidden states to see effective dimensionality
# Center
A_state_centered = A_state_flat - np.mean(A_state_flat, axis=0)
B_state_centered = B_state_flat - np.mean(B_state_flat, axis=0)

# SVD
U_A, s_A, Vt_A = np.linalg.svd(A_state_centered, full_matrices=False)
U_B, s_B, Vt_B = np.linalg.svd(B_state_centered, full_matrices=False)
print("A state singular values (top 20):", s_A[:20])
print("A state singular values: number > 1e-6:", np.sum(s_A > 1e-6))
print("B state singular values (top 20):", s_B[:20])
print("B state singular values: number > 1e-6:", np.sum(s_B > 1e-6))

# Compute principal angles between the two state subspaces
# Use the top K directions that capture most variance
# Let's find K such that 99.9% variance is captured
var_A = s_A**2
cumsum_A = np.cumsum(var_A) / np.sum(var_A)
K_A = np.searchsorted(cumsum_A, 0.999) + 1
var_B = s_B**2
cumsum_B = np.cumsum(var_B) / np.sum(var_B)
K_B = np.searchsorted(cumsum_B, 0.999) + 1
print(f"A: K={K_A} for 99.9% variance, B: K={K_B}")

# Principal angles between the top subspaces
# Basis for A state subspace: Vt_A[:K_A, :].T (64, K_A)
basis_A = Vt_A[:K_A, :].T
basis_B = Vt_B[:K_B, :].T
# Compute principal angles via SVD of cross-correlation
cross = basis_A.T @ basis_B
Uc, sc, Vtc = np.linalg.svd(cross)
print("Principal angles cosines (top 10):", sc[:10])
print("Principal angles (degrees) (top 10):", np.arccos(np.clip(sc[:10], -1, 1)) * 180 / np.pi)

# Also check if A state can be linearly mapped to B state?
# Linear regression: B_state = A_state @ M
# Solve least squares
M, residuals, rank, s = np.linalg.lstsq(A_state_flat, B_state_flat, rcond=None)
print("\nLinear map A->B residual norm:", np.linalg.norm(residuals))
# Check how well A state predicts B state
B_pred = A_state_flat @ M
error = B_state_flat - B_pred
rel_error = np.linalg.norm(error) / np.linalg.norm(B_state_flat)
print("Relative error:", rel_error)

# Check outputs directly
A_out_flat = A_outputs.reshape(-1, 4)
B_out_flat = B_outputs.reshape(-1, 4)
print("\nA output mean:", np.mean(A_out_flat, axis=0))
print("A output std:", np.std(A_out_flat, axis=0))
print("B output mean:", np.mean(B_out_flat, axis=0))
print("B output std:", np.std(B_out_flat, axis=0))
