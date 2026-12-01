# WHY: Generate 8 additional 4096-step test sequences (5 fresh public-law draws + 3 extreme boundary sequences) for Pass 3 cross-checking against source.
import numpy as np

rng = np.random.default_rng(987654321)
T = 4096
X2 = np.zeros((8, T, 3), dtype=np.float64)
grid_x2 = (2 * np.arange(128) - 127) / 128.0

# 0..4: 5 fresh draws from exact public input law
for k in range(5):
    X2[k, :, 0] = rng.choice([-1.0, 1.0], size=T)
    X2[k, :, 1] = rng.choice([-1.0, 1.0], size=T)
    X2[k, :, 2] = rng.choice(grid_x2, size=T)

# 5: Constant x2 = +1.0, random x0, x1
X2[5, :, 0] = rng.choice([-1.0, 1.0], size=T)
X2[5, :, 1] = rng.choice([-1.0, 1.0], size=T)
X2[5, :, 2] = 1.0

# 6: Constant x2 = -1.0, stay in S0 for first 100 steps then random
X2[6, :100, 0] = 1.0
X2[6, :100, 1] = 1.0
X2[6, 100:, 0] = rng.choice([-1.0, 1.0], size=T - 100)
X2[6, 100:, 1] = rng.choice([-1.0, 1.0], size=T - 100)
X2[6, :, 2] = -1.0

# 7: Constant x2 = 0.0, alternating x0, x1
X2[7, :, 0] = np.where(np.arange(T) % 2 == 0, -1.0, 1.0)
X2[7, :, 1] = np.where((np.arange(T) // 2) % 2 == 0, -1.0, 1.0)
X2[7, :, 2] = 0.0

np.save("/work/test_inputs_2.npy", X2)
print("Saved /work/test_inputs_2.npy:", X2.shape)
