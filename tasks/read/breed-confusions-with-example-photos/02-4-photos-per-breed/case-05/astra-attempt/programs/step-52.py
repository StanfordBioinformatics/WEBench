# WHY: Create the required score matrix from the previously measured outputs,
# using whole-photo bootstrap frequencies as uncertainty scores.
import numpy as np
from itertools import product

P = np.load("/work/panel_probs.npy")
per_photo = P.mean(axis=0)
indices = np.array(list(product(range(4), repeat=4)))
bootstrap_means = per_photo[:, indices, :].mean(axis=2)
S = np.stack([
    np.bincount(bootstrap_means[j].argmax(axis=1), minlength=8)
    for j in range(8)
]).astype(np.float64)
S /= S.sum(axis=1, keepdims=True)

assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Selected output units:", S.argmax(axis=1).tolist())
print("S:\n", S)
