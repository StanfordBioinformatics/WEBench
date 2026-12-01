# WHY: Generate 8 test sequences of length 4096 (6 from the public input law + 2 stress sequences) to verify /work/answer.npz against source via EXECUTE.
import numpy as np

rng = np.random.default_rng(20261129)
T = 4096
X = np.zeros((8, T, 3), dtype=np.float64)

grid_x2 = (2 * np.arange(128) - 127) / 128.0

# 0..5: 6 independent draws from the exact public input law
for k in range(6):
    X[k, :, 0] = rng.choice([-1.0, 1.0], size=T)
    X[k, :, 1] = rng.choice([-1.0, 1.0], size=T)
    X[k, :, 2] = rng.choice(grid_x2, size=T)

# 6: Stay in S0 every step ((+1, +1) -> S0 from S0) so inc1 == 1 every single step (48 overflows of Counter 1!)
# Vary x[2] across extreme boundary values {-1, +1, 0, grid}
X[6, :, 0] = 1.0
X[6, :, 1] = 1.0
pattern_x2 = np.array([1.0, -1.0, 0.0, 127/128, -127/128, 0.5, -0.5, 1/128])
X[6, :, 2] = np.resize(pattern_x2, T)

# 7: Random x0, x1 with boundary x2 in {-1.0, 0.0, +1.0} and a long block of S3 self-loops / S1 self-loops (no increments)
X[7, :, 0] = rng.choice([-1.0, 1.0], size=T)
X[7, :, 1] = rng.choice([-1.0, 1.0], size=T)
# Put a stretch of no-increment steps around t=1000..1500
X[7, 1000:1500, 0] = 1.0
X[7, 1000:1500, 1] = -1.0  # S0->S3, S3->S3; S1->S2->S1->S2; tests holding counters
X[7, :, 2] = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=T)

np.save("/work/test_inputs.npy", X)
print("Saved /work/test_inputs.npy:", X.shape, X.dtype, "min/max x2:", X[:, :, 2].min(), X[:, :, 2].max())
