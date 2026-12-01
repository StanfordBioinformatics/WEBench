# WHY: Compute norms of fc2_w rows and see if they correlate with anything.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
norms = np.linalg.norm(fc2_w, axis=1)
print("Norms of fc2_w rows:")
for i in range(12):
    print(f"  unit {i}: {norms[i]:.6f}")

# Also check the norms of W_eff rows
W_eff = fc2_w @ W['fc1_w']
norms_eff = np.linalg.norm(W_eff, axis=1)
print("\nNorms of W_eff rows:")
for i in range(12):
    print(f"  unit {i}: {norms_eff[i]:.6f}")

# Compare with known units
print("\nKnown units: unit 2 (Pomeranian), unit 4 (Saint Bernard), unit 5 (Pit Bull)")
print("Their norms (fc2_w):", norms[2], norms[4], norms[5])
print("Their norms (W_eff):", norms_eff[2], norms_eff[4], norms_eff[5])
