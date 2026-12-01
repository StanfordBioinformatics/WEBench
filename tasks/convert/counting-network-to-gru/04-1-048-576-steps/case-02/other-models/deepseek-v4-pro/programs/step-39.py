# WHY: Check if source states lie in a lower-dimensional subspace
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state'][0]  # (4096, 52)
print("States shape:", states.shape)

# Compute SVD to find effective rank
U, S, Vt = np.linalg.svd(states, full_matrices=False)
print("Singular values:", S[:20])
print("Sum of singular values:", np.sum(S))
# Find number of singular values > 1e-10 relative to max
S_norm = S / S[0]
rank = np.sum(S_norm > 1e-10)
print("Numerical rank:", rank)
# Also check if any units are constant or linear combinations of others
# Compute correlation matrix
corr = np.corrcoef(states.T)
# Find pairs with correlation > 0.9999
high_corr = []
for i in range(52):
    for j in range(i+1, 52):
        if np.abs(corr[i,j]) > 0.9999:
            high_corr.append((i, j, corr[i,j]))
print("Highly correlated pairs:", high_corr)
