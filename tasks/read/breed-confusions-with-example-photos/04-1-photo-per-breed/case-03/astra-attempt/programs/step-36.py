# WHY: Write the inferred score matrix with explicitly judgmental confidence scores; no fitting, optimization, or network evaluation.
import numpy as np

S = np.array([
    [8,   70,  10,  3,   1,   2,    1,    5],
    [82,   5,   1,  6,   1,   4,    0.5,  0.5],
    [0.5,  0.5,24,  0.5,70,   0.5,  1,    3],
    [3,    2,   0.5,80,  0.5,13,    0.5,  0.5],
    [0.1,  0.1, 0.5,0.1, 1,   0.1, 97.5,  0.6],
    [15,  10,   5, 15,   2,  45,    5,    3],
    [0.5,  0.5, 1,  0.2, 1,   0.3,  3.5, 93],
    [4,   15,  60,  1,  10,   0.5,  1.5,  8],
], dtype=np.float64)
S /= S.sum(axis=1, keepdims=True)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert np.array_equal(S.argmax(axis=1), [1,0,4,3,6,5,7,2])
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
