# WHY: Write descriptive bootstrap-support scores from measured outputs, without fitting or optimizing.
import numpy as np
photo_probs = np.load("/work/paired_probs.npy").copy()
sensitivity = np.load("/work/sensitivity_photo_means.npy")
photo_probs[0] = sensitivity[0]
photo_probs[2] = sensitivity[1]

rng = np.random.default_rng(415)
S = np.empty((8, 8), dtype=np.float64)
for j in range(8):
    draws = rng.integers(0, 8, size=(100000, 8))
    winners = photo_probs[j, draws].mean(axis=1).argmax(axis=1)
    support = np.bincount(winners, minlength=8).astype(np.float64) / len(winners)
    S[j] = 0.99 * support + 0.01 / 8

assert S.shape == (8, 8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
np.set_printoptions(precision=4, suppress=True)
print("Scores:\n", S)
print("Predicted units:", S.argmax(axis=1))
print("Mean-probability leaders:", photo_probs.mean(axis=1).argmax(axis=1))
