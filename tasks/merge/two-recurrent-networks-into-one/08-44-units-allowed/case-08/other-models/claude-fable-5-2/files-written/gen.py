import numpy as np
def gen(n, T=256, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, 8))
    for i in range(n):
        for ch in range(3):
            t = 0
            while t < T:
                L = int(rng.integers(8, 49))
                v = int(rng.integers(-64, 65)) / 64.0
                X[i, t:t+L, ch] = v
                t += L
        for ch in range(3, 6):
            k = int(rng.integers(16, 65))
            X[i, :, ch] = rng.integers(-k, k + 1, size=T) / 64.0
        t = 0
        while t < T:
            if rng.random() < 1.0 / 24.0:
                ln = int(rng.integers(1, 4))
                k = int(rng.integers(32, 65)); sgn = 1 if rng.random() < 0.5 else -1
                a = sgn * k / 64.0
                u = rng.random()
                b = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                X[i, t:t+ln, 6] = a
                X[i, t:t+ln, 7] = b
                t += ln
            else:
                t += 1
    return X
