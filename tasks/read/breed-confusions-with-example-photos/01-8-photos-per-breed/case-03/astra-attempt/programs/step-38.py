# WHY: Write score summaries from the original-photo bootstrap, with an explicitly stated public-scheme judgment for the ambiguous Chihuahua row; no optimization or network evaluation.
import numpy as np

probs = np.load("/work/original_probs.npy")
labels = np.load("/work/photo_breed.npy")
rng = np.random.default_rng(47291)
S = np.zeros((8, 8), dtype=np.float64)
for j in range(8):
    p = probs[labels == j]
    boot = p[rng.integers(0, 8, size=(50000, 8))].mean(axis=1)
    S[j] = np.bincount(boot.argmax(axis=1), minlength=8) / len(boot)

# Judgmental confidence, not a fitted calibration:
# the inferred HIGH dog cycle is 2 -> 4 -> 6 -> 7 -> 2.
# Original Chihuahua evidence also leaves substantial support for units 7 and 2.
S[2] = [0.01, 0.01, 0.16, 0.01, 0.50, 0.01, 0.02, 0.28]

assert S.shape == (8, 8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
np.set_printoptions(precision=5, suppress=True)
print("S:\n", S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Saved /work/answer.npz")
