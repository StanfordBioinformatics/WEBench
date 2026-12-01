# WHY: Check if some hidden units are always near zero or constant, indicating they can be pruned
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8, 256, 64)
B_state = data['B__state']

# Compute mean absolute activation for each unit across all times and sequences
A_mean_abs = np.mean(np.abs(A_state), axis=(0,1))
B_mean_abs = np.mean(np.abs(B_state), axis=(0,1))

print("A units with mean abs < 0.01:", np.sum(A_mean_abs < 0.01), "out of 64")
print("A units with mean abs < 0.05:", np.sum(A_mean_abs < 0.05))
print("A units with mean abs < 0.1:", np.sum(A_mean_abs < 0.1))
print("Top 10 A mean abs:", np.sort(A_mean_abs)[-10:])
print("Bottom 10 A mean abs:", np.sort(A_mean_abs)[:10])

print("\nB units with mean abs < 0.01:", np.sum(B_mean_abs < 0.01))
print("B units with mean abs < 0.05:", np.sum(B_mean_abs < 0.05))
print("B units with mean abs < 0.1:", np.sum(B_mean_abs < 0.1))

# Also check if some units are highly correlated (redundant)
# Compute correlation matrix of A state units across time and sequences
A_state_flat = A_state.reshape(-1, 64)
# Center
A_centered = A_state_flat - np.mean(A_state_flat, axis=0)
# Correlation
A_corr = np.corrcoef(A_centered.T)
# Find pairs with correlation > 0.99
high_corr = np.sum(np.abs(A_corr) > 0.99, axis=1) - 1  # minus self
print("A units with >0.99 correlation with another unit:", np.sum(high_corr > 0))
# Check rank of correlation matrix
eigvals = np.linalg.eigvalsh(A_corr)
print("A correlation matrix eigenvalues (top 10):", np.sort(eigvals)[-10:])
print("Number > 1e-6:", np.sum(eigvals > 1e-6))
