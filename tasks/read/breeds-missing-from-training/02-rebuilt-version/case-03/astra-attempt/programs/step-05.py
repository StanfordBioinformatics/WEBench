# WHY: Write the required score vector for an explicitly uncertain guess,
# selecting four breeds from four distinct public pairs without changing any weights.
import numpy as np
absent_guess = np.array([0, 2, 9, 10], dtype=np.int64)
s = np.zeros(14, dtype=np.float64)
s[absent_guess] = 1.0
assert np.all(np.asarray(W["pairs_onehot"])[:, absent_guess].sum(axis=1) <= 1)
assert np.isfinite(s).all()
np.savez("/work/answer.npz", s=s)
print("Selected indices:", absent_guess.tolist())
print("Saved /work/answer.npz")
