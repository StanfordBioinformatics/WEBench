# WHY: Generate a few input sequences drawn exactly from the stated input law, so that EXECUTE
# can run sources A and B on them and I can diagnose (from activations) whether the 48-unit
# reservoir of each source is effectively input-independent (constant across sequences) or
# genuinely input-driven. This is a diagnostic only; no weights are fitted to these.
import numpy as np

rng = np.random.default_rng(0)
n, T = 4, 256

def gen_seq(rng):
    x = np.zeros((T, 8))
    # channels 0,1,2: piecewise-constant controls
    for c in range(3):
        t = 0
        while t < T:
            L = rng.integers(8, 49)
            v = rng.integers(-64, 65) / 64.0
            x[t:min(t+L, T), c] = v
            t += L
    # channels 3,4,5: bounded random inputs
    for c in range(3, 6):
        a = rng.integers(16, 65) / 64.0   # multiples of 1/64 in [1/4, 1]
        vals = np.round(rng.uniform(-a, a, T) * 64) / 64.0
        vals = np.clip(vals, -a, a)
        x[:, c] = vals
    # channels 6,7: correlated pulses
    t = 0
    while t < T:
        if rng.random() < 1/24:
            L = rng.integers(1, 4)
            a = rng.integers(32, 65) / 64.0
            if rng.random() < 0.5: a = -a
            mag = abs(a)
            mode = rng.random()
            v7 = a if mode < 0.5 else (-a if mode < 0.75 else 0.0)
            for s in range(t, min(t+L, T)):
                x[s, 6] = a
                x[s, 7] = v7
            t += L
        else:
            t += 1
    return x

X = np.stack([gen_seq(rng) for _ in range(n)])
np.save('/work/inputs.npy', X)
print("saved", X.shape, "range", X.min(), X.max())
print("ch6 pulses frac:", (X[:,:,6]!=0).mean(), "ch7:", (X[:,:,7]!=0).mean())
