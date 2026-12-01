# WHY: Load n-gate data from pass 2 to see the distribution of n_t values (after tanh).
import numpy as np

data = np.load('/work/pass_2.npz')
A_n = data['A__new_gate']  # (8, 256, 64)
B_n = data['B__new_gate']  # (8, 256, 64)

print("A n-gate statistics:")
print("  min:", A_n.min(), "max:", A_n.max())
print("  mean:", A_n.mean())
# Fraction of values near -1, 0, 1
near_neg1 = np.mean(A_n < -0.9)
near_pos1 = np.mean(A_n > 0.9)
near_zero = np.mean(np.abs(A_n) < 0.1)
print(f"  fraction < -0.9: {near_neg1:.4f}")
print(f"  fraction > 0.9: {near_pos1:.4f}")
print(f"  fraction in (-0.1, 0.1): {near_zero:.4f}")

# Per-unit statistics
for i in range(64):
    vals = A_n[:, :, i].ravel()
    print(f"  unit {i:2d}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}, std={vals.std():.4f}")

# Do the same for B later.
