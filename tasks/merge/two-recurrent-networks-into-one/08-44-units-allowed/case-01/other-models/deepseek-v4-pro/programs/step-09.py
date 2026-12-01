# WHY: Load the hidden states from pass 1 and compute PCA to understand dimensionality.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8, 256, 64)
B_state = data['B__state']  # (8, 256, 64)
A_out = data['A__outputs']  # (8, 256, 4)
B_out = data['B__outputs']  # (8, 256, 4)

print("A state shape:", A_state.shape)
print("B state shape:", B_state.shape)

# Reshape to (N, 64)
A_flat = A_state.reshape(-1, 64)
B_flat = B_state.reshape(-1, 64)

# SVD of uncentered data (equivalent to PCA without centering)
Ua, sa, Vta = np.linalg.svd(A_flat, full_matrices=False)
Ub, sb, Vtb = np.linalg.svd(B_flat, full_matrices=False)

print("\nA state singular values:")
print(sa)
print("Cumulative explained variance (sum of squares):")
cumsum_a = np.cumsum(sa**2) / np.sum(sa**2)
print(cumsum_a)

print("\nB state singular values:")
print(sb)
cumsum_b = np.cumsum(sb**2) / np.sum(sb**2)
print(cumsum_b)

# Determine K for 99.9% variance
K_a = np.searchsorted(cumsum_a, 0.999) + 1
K_b = np.searchsorted(cumsum_b, 0.999) + 1
print(f"\nK for 99.9% variance: A={K_a}, B={K_b}, total={K_a+K_b}")

# Also 99% and 99.99%
print("99%: A", np.searchsorted(cumsum_a, 0.99)+1, "B", np.searchsorted(cumsum_b, 0.99)+1)
print("99.99%: A", np.searchsorted(cumsum_a, 0.9999)+1, "B", np.searchsorted(cumsum_b, 0.9999)+1)

# Let's also look at the output variance to understand normalization
print("\nA output variance per channel (over time and sequences):")
print(np.var(A_out, axis=(0,1)))
print("B output variance per channel:")
print(np.var(B_out, axis=(0,1)))
