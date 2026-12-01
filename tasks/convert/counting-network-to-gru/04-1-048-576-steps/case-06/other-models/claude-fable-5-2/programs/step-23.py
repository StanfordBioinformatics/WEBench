# WHY: Build deterministic stress inputs (constant / periodic sign patterns, long event-free stretches, boundary x2 values) for one more source-vs-answer EXECUTE comparison.
import numpy as np
rng = np.random.default_rng(999)
k, T = 8, 4096
x = np.zeros((k, T, 3))
x[:, :, 2] = (2 * rng.integers(0, 128, size=(k, T)) - 127) / 128.0
x[0, :, 0], x[0, :, 1] = -1.0, -1.0
x[1, :, 0], x[1, :, 1] = -1.0, 1.0
x[2, :, 0], x[2, :, 1] = 1.0, -1.0
x[3, :, 0], x[3, :, 1] = 1.0, 1.0
t = np.arange(T)
x[4, :, 0] = np.where(t % 2 == 0, 1.0, -1.0); x[4, :, 1] = np.where(t % 2 == 0, 1.0, -1.0)
pat = np.array([[1, 1], [-1, 1], [1, -1]], dtype=float)
x[5, :, :2] = pat[t % 3]
x[6, :, 0] = rng.choice([-1.0, 1.0], size=T); x[6, :, 1] = rng.choice([-1.0, 1.0], size=T)
x[6, 1000:3000, 0] = 1.0; x[6, 1000:3000, 1] = -1.0
x[7, :, 0] = rng.choice([-1.0, 1.0], size=T); x[7, :, 1] = rng.choice([-1.0, 1.0], size=T)
x[7, :, 2] = rng.choice([-1.0, -0.5, 0.0, 0.3, 1.0], size=T)
np.save('/work/in_e.npy', x)
print(x.shape, np.abs(x).max())
