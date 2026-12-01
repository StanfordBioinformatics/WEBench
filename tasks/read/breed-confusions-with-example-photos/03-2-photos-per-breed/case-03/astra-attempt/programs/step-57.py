# WHY: Write the stated mechanism-informed confidence scores; no fitting or network evaluation.
import numpy as np
S = np.array([
    [3,   80,  10,  3,   1,   1,   0.5, 1.5],
    [6,    4, 0.5, 86, 0.5,   2,   0.5, 0.5],
    [1,    2,  37,  2,  55,   1,     1,   1],
    [3,    1, 0.5, 35, 0.5,  59,   0.5, 0.5],
    [0.2,0.2, 0.5,0.1,   1, 0.2,    97, 0.8],
    [83,   9,   3,  1,   1,   1,     1,   1],
    [0.5,0.2, 0.3,0.1, 0.2, 0.2,   0.5,  98],
    [1,   10,  80,  2,   5,   1,   0.5, 0.5],
], dtype=np.float64)
S /= S.sum(axis=1, keepdims=True)
assert S.shape == (8,8) and np.isfinite(S).all() and (S >= 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
