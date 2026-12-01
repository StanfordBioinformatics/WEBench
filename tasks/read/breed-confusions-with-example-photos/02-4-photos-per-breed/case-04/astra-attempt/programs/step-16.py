# WHY: Write the direct empirical score matrix from the unmodified supplied photographs.
# Augmentations were robustness checks, not additional independent photographs.
import numpy as np
S = np.asarray(np.load("/work/original_means.npy"), dtype=np.float64)
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Selected output units:", S.argmax(axis=1).tolist())
print("Saved /work/answer.npz")
