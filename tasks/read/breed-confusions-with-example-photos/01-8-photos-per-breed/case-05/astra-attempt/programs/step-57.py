# WHY: Write the requested score matrix directly from measured original-photo probabilities, without fitting.
import numpy as np

p = np.load("/work/original_probabilities.npy")
S = p.mean(axis=1).astype(np.float64)
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Predicted units by listed breed:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
