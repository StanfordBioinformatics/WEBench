# WHY: Save the descriptive score matrix from the completed EXECUTE measurements.
import numpy as np

S = np.load("/work/means_all25.npy").astype(np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
print("Saved /work/answer.npz with exactly S, dtype", S.dtype)
