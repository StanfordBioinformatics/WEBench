# WHY: Save the direct original-photo score summary in the required schema, without altering weights.
import numpy as np

S = np.load("/work/base_means.npy").astype(np.float64)
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Predicted units by breed index:", S.argmax(axis=1).tolist())
print("dtype:", S.dtype, "row sums:", S.sum(axis=1))
