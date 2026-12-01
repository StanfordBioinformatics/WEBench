# WHY: Confirm the shared weight direction of suppressed outputs and save the inferred relabelling matrix.
import numpy as np
V = np.asarray(W["fc2_w"])
suppressed = [0, 3, 5, 6, 10, 11]
direction = V[suppressed].mean(axis=0)
cosines = (V @ direction) / (np.linalg.norm(V, axis=1) * np.linalg.norm(direction))
print("Cosine with shared suppression direction:")
for j, value in enumerate(cosines):
    print(j, round(float(value), 4))

labels = np.array([1, 1, 2, 1, 4, 8, 8, 7, 8, 9, 1, 8])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Saved labels:", labels.tolist())
