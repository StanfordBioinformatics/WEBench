# WHY: Generate input sequences that follow the stated input law (only inputs; no network is run here) and save batches for EXECUTE passes.
import numpy as np
def sample_law(n, T, rng):
    X = np.zeros((n, T, 8))
    for i in range(n):
        for ch in range(3):
            t = 0
            while t < T:
                Ls = rng.integers(8, 49)
                v = rng.integers(-64, 65) / 64.0
                X[i, t:t + Ls, ch] = v
                t += Ls
        for ch in range(3, 6):
            k = rng.integers(16, 65)
            X[i, :, ch] = rng.integers(-k, k + 1, size=T) / 64.0
        t = 0
        while t < T:
            if rng.random() < 1 / 24:
                Lp = rng.integers(1, 4)
                k = rng.integers(32, 65) * (1 if rng.random() < 0.5 else -1)
                a = k / 64.0
                u = rng.random()
                b = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                X[i, t:t + Lp, 6] = a
                X[i, t:t + Lp, 7] = b
                t += Lp
            else:
                t += 1
    return X
rng = np.random.default_rng(20261128)
pool = sample_law(160, 256, rng)
np.save("/work/pool.npy", pool)
for k in range(8):
    np.save("/work/in8_%d.npy" % k, pool[8 * k:8 * k + 8])
for k in range(6):
    np.save("/work/in16_%d.npy" % k, pool[64 + 16 * k:64 + 16 * k + 16])
print(pool.shape, "abs max", np.abs(pool).max())
print("per-channel variance:", np.round(pool.reshape(-1, 8).var(0), 4))
print("cov ch6,ch7:", np.round(np.cov(pool.reshape(-1, 8)[:, 6], pool.reshape(-1, 8)[:, 7])[0, 1], 4))
print("fraction steps in pulse:", (pool[:, :, 6] != 0).mean())
print("all multiples of 1/64:", np.allclose(pool * 64, np.round(pool * 64)))
