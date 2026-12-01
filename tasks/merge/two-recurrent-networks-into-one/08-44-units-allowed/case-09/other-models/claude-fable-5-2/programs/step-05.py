# WHY: generate input sequences from the stated input law (for EXECUTE measurements and later candidate comparison); no network is run here
import numpy as np
def gen(n, T, rng):
    X = np.zeros((n, T, 8))
    for i in range(n):
        for ch in range(3):
            t = 0
            while t < T:
                L = int(rng.integers(8, 49)); v = int(rng.integers(-64, 65))/64
                X[i, t:t+L, ch] = v; t += L
        for ch in range(3, 6):
            k = int(rng.integers(16, 65))
            X[i, :, ch] = rng.integers(-k, k+1, size=T)/64
        t = 0
        while t < T:
            if rng.random() < 1/24:
                D = int(rng.integers(1, 4)); k = int(rng.integers(32, 65))*int(rng.choice([-1, 1])); a = k/64
                u = rng.random(); b = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                X[i, t:t+D, 6] = a; X[i, t:t+D, 7] = b; t += D
            else:
                t += 1
    return X
rng = np.random.default_rng(20261128)
X = gen(96, 256, rng)
np.save('/work/in_all.npy', X)
for j in range(12):
    np.save('/work/in_s%d.npy' % j, X[8*j:8*(j+1)])
print(X.shape, X.min(), X.max(), np.abs(X*64-np.round(X*64)).max())
print('per-channel var', X.reshape(-1, 8).var(0))
print('frac pulse', (X[:, :, 6] != 0).mean(), 'corr67', np.mean(X[:, :, 6]*X[:, :, 7]))
