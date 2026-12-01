# WHY: Create test input sequences (law-distributed and stress patterns) for EXECUTE comparisons between source and candidate.
import numpy as np
rng = np.random.default_rng(12345)
k, T = 8, 4096
x = np.zeros((k, T, 3))
x[:, :, 0] = rng.choice([-1.0, 1.0], size=(k, T))
x[:, :, 1] = rng.choice([-1.0, 1.0], size=(k, T))
x[:, :, 2] = (2 * rng.integers(0, 128, size=(k, T)) - 127) / 128.0
# seq 5: constant (+,+): by the weight analysis this keeps the automaton in D with a counter event every step
x[5, :, 0] = 1.0; x[5, :, 1] = 1.0
# seq 6: extreme analogue values only
x[6, :, 2] = rng.choice([-127/128, -1/128, 1/128, 127/128], size=T)
# seq 7: signs biased towards (+,+)
x[7, :, 0] = np.where(rng.random(T) < 0.85, 1.0, -1.0)
x[7, :, 1] = np.where(rng.random(T) < 0.85, 1.0, -1.0)
np.save('/work/in_a.npy', x)
print(x.shape, x.dtype, x[:2, :3])
