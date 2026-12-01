# WHY: Save explicit judgment scores from the measured evidence and public confusion prior; no fitting is performed.
import numpy as np

S = np.array([
    [3,  1,  1,  2,  1,  4, 87,  1],
    [1, 28,  3,  3, 10,  1,  4, 50],
    [1,  1,  3,  1, 91,  1,  1,  1],
    [7,  1,  1, 15,  1, 69,  5,  1],
    [1,  1, 75,  1,  4, 16,  1,  1],
    [68, 2, 13,  2,  2,  7,  5,  1],
    [2,  1,  1, 85,  1,  1,  8,  1],
    [1, 61,  1,  5,  1,  1,  1, 29],
], dtype=np.float64) / 100.0

assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
