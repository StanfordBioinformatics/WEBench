# WHY: Record the inferred winning-unit beliefs as the required score matrix; no weights are changed.
import numpy as np

S = np.array([
    [12, 78,  5,  1, 0.5,  1, 0.5,  2],
    [2.5, 2.5, 0.5, 87, 0.5, 6.5, 0.1, 0.4],
    [1.5, 2.5, 28, 1, 63, 0.5, 1.5, 2],
    [3.5, 1.5, 0.5, 30, 0.5, 63, 0.5, 0.5],
    [0.1, 0.1, 0.6, 0.1, 3, 0.1, 95, 1],
    [52, 8, 2, 2, 1, 7, 3, 25],
    [4, 4, 1, 0.5, 0.5, 0.5, 4.5, 85],
    [4, 11, 75, 2, 5, 0.5, 0.5, 2]
], dtype=np.float64)
S /= S.sum(axis=1, keepdims=True)
np.savez("/work/answer.npz", S=S)
print("Shape:", S.shape, "dtype:", S.dtype)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
