# WHY: Record the inferred relabelling and verify its matrix constraints; count strong positive weights as a final weight-only summary.
import numpy as np
V = np.asarray(W["fc2_w"])
print("Counts of fc2 weights above 0.10, by class:", (V > 0.10).sum(axis=1))
labels = np.array([6, 6, 8, 6, 4, 5, 6, 8, 8, 9, 8, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert M.dtype == np.float64
assert np.all(M.sum(axis=1) == 1.0)
assert np.all((M == 0.0) | (M == 1.0))
np.savez("/work/answer.npz", M=M)
print("Saved /work/answer.npz")
print("Training labels by original class:", labels.tolist())
