# WHY: Generate further independent law-distributed input batches (8 sequences x 4096 steps each) for additional source-vs-answer EXECUTE comparisons.
import numpy as np
for b, seed in enumerate([101, 202, 303, 404], start=1):
    rng = np.random.default_rng(seed)
    k, T = 8, 4096
    x = np.zeros((k, T, 3))
    x[:, :, 0] = rng.choice([-1.0, 1.0], size=(k, T))
    x[:, :, 1] = rng.choice([-1.0, 1.0], size=(k, T))
    x[:, :, 2] = (2 * rng.integers(0, 128, size=(k, T)) - 127) / 128.0
    np.save(f'/work/in_d{b}.npy', x)
    print(b, x.shape, x[0, :2])
