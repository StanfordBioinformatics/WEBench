# WHY: Write a generator for the stated input law and save batches of input sequences for EXECUTE passes (no network is run here).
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
for b in range(12):
    X = gen(8, seed=1000 + b)
    assert X.shape == (8, 256, 8) and np.all(np.abs(X) <= 1) and np.allclose(X * 64, np.round(X * 64))
    np.save('/work/in_%d.npy' % b, X)
X = np.load('/work/in_0.npy')
print(X.shape, X.std(axis=(0, 1)), X.mean(axis=(0, 1)))
print("pulse active frac:", (X[:, :, 6] != 0).mean())
import inspect
open('/work/gen.py', 'w').write("import numpy as np\n" + inspect.getsource(gen))
