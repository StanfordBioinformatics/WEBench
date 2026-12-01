# WHY: Generate 5 fresh diagnostic sequences from the stated input law (new seed, disjoint from
# the reduction/evaluation set) for an independent validation pass of the candidate vs sources.
import numpy as np
rng = np.random.default_rng(31337)
n, T = 5, 256
X = np.zeros((n, T, 8))
for s in range(n):
    for ch in range(3):
        t = 0
        while t < T:
            L = int(rng.integers(8, 49)); v = int(rng.integers(-64, 65))/64.
            X[s, t:min(t+L, T), ch] = v; t += L
    for ch in range(3, 6):
        k = int(rng.integers(16, 65))
        for t in range(T): X[s, t, ch] = int(rng.integers(-k, k+1))/64.
    t = 0
    while t < T:
        if rng.random() < 1/24:
            d = int(rng.integers(1, 4)); k = int(rng.integers(32, 65))
            a = k/64. * (1 if rng.random() < .5 else -1)
            c7 = a if rng.random() < .5 else (-a if rng.random() < .5 else 0.0)
            X[s, t:min(t+d, T), 6] = a; X[s, t:min(t+d, T), 7] = c7; t += d
        else: t += 1
np.save("/work/inputs_val.npy", X)
print("saved", X.shape, "pulse frac:", (X[:,:,6]!=0).mean())
