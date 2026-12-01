# WHY: Write a direct statistical summary of measured outputs, treating the eight photos—not their views—as independent units.
import numpy as np
from math import factorial

p = np.load("/work/all_probs.npy").mean(axis=0)  # breed, original photo, output unit

def compositions(total, parts):
    if parts == 1:
        yield (total,)
    else:
        for n in range(total + 1):
            for tail in compositions(total - n, parts - 1):
                yield (n,) + tail

counts = np.asarray(list(compositions(8, 8)), dtype=np.int64)
mass = np.array([
    factorial(8) / np.prod([factorial(int(n)) for n in c]) / (8**8)
    for c in counts
], dtype=np.float64)
S = np.empty((8,8), dtype=np.float64)
for j in range(8):
    resampled_means = (counts @ p[j]) / 8
    S[j] = np.bincount(resampled_means.argmax(axis=1),
                      weights=mass, minlength=8)
S /= S.sum(axis=1, keepdims=True)
assert S.shape == (8,8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
np.set_printoptions(precision=6,suppress=True)
print("Exact bootstrap scores:\n",S)
print("Predicted units:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz")
