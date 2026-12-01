# WHY: Save the direct full-frame measurement summary as the required score matrix.
import numpy as np
S = np.asarray(np.load("/work/full_frame_means.npy"), dtype=np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1).tolist())
