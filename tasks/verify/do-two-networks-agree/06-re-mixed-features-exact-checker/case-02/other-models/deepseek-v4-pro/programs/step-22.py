# WHY: analyze row-wise similarity between A_W1 and B_W1
import numpy as np

A_W1 = W['A_W1']
B_W1 = W['B_W1']

normsA = np.linalg.norm(A_W1, axis=1)
normsB = np.linalg.norm(B_W1, axis=1)
normsA[normsA==0] = 1
normsB[normsB==0] = 1
A_norm = A_W1 / normsA[:,None]
B_norm = B_W1 / normsB[:,None]
sim = A_norm @ B_norm.T
max_sim = np.max(sim, axis=1)
print("Max similarity per A row: min={:.6f}, mean={:.6f}, max={:.6f}".format(max_sim.min(), max_sim.mean(), max_sim.max()))
print("Count >0.9999:", (max_sim > 0.9999).sum())
print("Count >0.999:", (max_sim > 0.999).sum())
# Check if there's a permutation where each row matches exactly up to scale
# Look at the best matches: are the scale factors consistent?
best_idx = np.argmax(sim, axis=1)
# For each matched pair, compute scale factor s such that A_row = s * B_row
scales = []
for i in range(256):
    j = best_idx[i]
    # s = A_row / B_row for a non-zero entry
    # but better: solve least squares s = (A·B)/(B·B)
    s = np.dot(A_W1[i], B_W1[j]) / np.dot(B_W1[j], B_W1[j])
    scales.append(s)
scales = np.array(scales)
print("scales min, max:", scales.min(), scales.max())
# Check if A_W1 ≈ scales * B_W1[best_idx]
reconstructed = scales[:,None] * B_W1[best_idx]
diff = np.abs(A_W1 - reconstructed).max()
print("Max diff between A_W1 and scaled matched B rows:", diff)
