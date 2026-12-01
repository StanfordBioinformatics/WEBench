# WHY: Generate 8 independent random sequences of length 4096 from the exact graded input law for a final verification pass (Pass 3) of /work/answer.npz against source.
import numpy as np

rng = np.random.default_rng(999999)
T = 4096
levels = (2 * np.arange(128) - 127) / 128.0
X = np.empty((8, T, 3), dtype=np.float64)
X[:, :, 0] = rng.choice([-1.0, 1.0], size=(8, T))
X[:, :, 1] = rng.choice([-1.0, 1.0], size=(8, T))
X[:, :, 2] = rng.choice(levels, size=(8, T))
np.save('/work/test_random8.npy', X)
print("Saved /work/test_random8.npy:", X.shape, X.dtype)
