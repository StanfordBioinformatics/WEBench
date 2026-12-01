# WHY: Generate 8 diverse length-4096 input sequences (6 from the public law + 2 stress tests for max counter rate and boundary x[2] values) for side-by-side EXECUTE verification.
import numpy as np

rng = np.random.default_rng(20261128)
T = 4096
X = np.zeros((8, T, 3), dtype=np.float64)

# Seqs 0..5: exact public input law
x2_grid = (2 * np.arange(128) - 127) / 128.0
for k in range(6):
    X[k, :, 0] = rng.choice([-1.0, 1.0], size=T)
    X[k, :, 1] = rng.choice([-1.0, 1.0], size=T)
    X[k, :, 2] = rng.choice(x2_grid, size=T)

# Seq 6: constant (x0=+1, x1=-1) so DFA stays in S0 every step -> max Counter 1 & Counter 2 rate
X[6, :, 0] = 1.0
X[6, :, 1] = -1.0
X[6, :, 2] = rng.choice([-1.0, -127/128, -0.5, 0.0, 0.5, 127/128, 1.0], size=T)

# Seq 7: periodic sweep of all 4 input pairs with boundary x[2] in {-1, +1}
pairs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float64)
# De Bruijn / pseudo-random sweep with extreme x[2]
idx = rng.integers(0, 4, size=T)
X[7, :, 0:2] = pairs[idx]
X[7, :, 2] = rng.choice([-1.0, 1.0], size=T)

np.save('/work/test_inputs.npy', X)
print("Saved /work/test_inputs.npy with shape:", X.shape)
