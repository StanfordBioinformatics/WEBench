# WHY: Write explicitly stated confidence scores for the inferred units; no fitting or network computation.
import numpy as np

S = np.array([
    [.070, .005, .005, .080, .005, .320, .510, .005],
    [.002, .025, .950, .002, .008, .002, .002, .009],
    [.010, .720, .130, .010, .025, .035, .020, .050],
    [.460, .005, .005, .380, .005, .085, .055, .005],
    [.002, .015, .015, .002, .930, .002, .002, .032],
    [.120, .005, .005, .580, .005, .240, .040, .005],
    [.250, .005, .005, .070, .005, .530, .130, .005],
    [.005, .100, .150, .015, .040, .005, .005, .680],
], dtype=np.float64)

assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Row maxima:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
print("Saved /work/answer.npz")
