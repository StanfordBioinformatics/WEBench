# WHY: Write the inferred breed-to-unit scores, with lower confidence for ambiguous breeds.
import numpy as np
S = np.array([
    [.060, .003, .002, .820, .003, .090, .020, .002],
    [.070, .170, .015, .025, .590, .090, .025, .015],
    [.025, .045, .170, .015, .025, .020, .020, .680],
    [.050, .160, .015, .035, .020, .035, .670, .015],
    [.010, .880, .005, .005, .080, .005, .010, .005],
    [.840, .005, .005, .085, .005, .035, .020, .005],
    [.035, .005, .005, .070, .005, .800, .075, .005],
    [.005, .020, .740, .005, .010, .005, .005, .210],
], dtype=np.float64)
assert S.shape == (8,8) and np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Row maxima:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
