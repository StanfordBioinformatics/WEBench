# WHY: Generate diagnostic input sequences strictly from the public input law (channels 0-2
# piecewise-constant controls, 3-5 bounded random, 6-7 correlated pulses), plus an all-zero
# probe, and save them for an EXECUTE pass to measure the sources' internal behavior.
import numpy as np
rng = np.random.default_rng(20240517)
n, T = 5, 256
X = np.zeros((n+2, T, 8))
for s in range(n):
    for ch in range(3):  # piecewise-constant controls
        t = 0
        while t < T:
            L = int(rng.integers(8, 49))
            v = int(rng.integers(-64, 65)) / 64.0
            X[s, t:min(t+L, T), ch] = v
            t += L
    for ch in range(3, 6):  # bounded random
        k = int(rng.integers(16, 65))
        for t in range(T):
            X[s, t, ch] = int(rng.integers(-k, k+1)) / 64.0
    # correlated pulses on channels 6,7
    t = 0
    while t < T:
        if rng.random() < 1/24:
            d = int(rng.integers(1, 4))
            k = int(rng.integers(32, 65))
            a = k/64.0 * (1 if rng.random() < 0.5 else -1)
            c7 = a if rng.random() < 0.5 else (-a if rng.random() < 0.5 else 0.0)
            X[s, t:min(t+d, T), 6] = a
            X[s, t:min(t+d, T), 7] = c7
            t += d
        else:
            t += 1
X[n] = 0.0            # all-zero probe
X[n+1, 0, :] = 1.0    # single step of all ones, then zeros (impulse probe)
np.save("/work/inputs.npy", X)
print(X.shape, "sample values ch0:", X[0, :20, 0])
print("pulse coverage frac:", (X[0,:,6]!=0).mean(), (X[1,:,6]!=0).mean())
print("ch3 range:", X[0,:,3].min(), X[0,:,3].max())
