# WHY: Generate 5 independent 256-step test sequences strictly from the public input law for EXECUTE evaluation (never used to fit weights).
import numpy as np

def sample_input_law(n_seq, T=256, seed=42):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_seq, T, 8), dtype=np.float64)
    vals_012 = np.arange(-64, 65, dtype=np.float64) / 64.0
    a_vals_345 = np.arange(16, 65, dtype=np.int64)  # multiples of 1/64 in [1/4, 1]
    a_vals_67 = np.concatenate([np.arange(-64, -31), np.arange(32, 65)]).astype(np.float64) / 64.0

    for i in range(n_seq):
        # Channels 0, 1, 2: piecewise-constant controls
        for c in range(3):
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_012[rng.integers(0, len(vals_012))]
                X[i, t:min(T, t + seg_len), c] = val
                t += seg_len
        # Channels 3, 4, 5: bounded random inputs
        for c in range(3, 6):
            k = int(a_vals_345[rng.integers(0, len(a_vals_345))])
            X[i, :, c] = rng.integers(-k, k + 1, size=T) / 64.0
        # Channels 6, 7: correlated pulses
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                dur = int(rng.integers(1, 4))
                a = a_vals_67[rng.integers(0, len(a_vals_67))]
                u = rng.random()
                if u < 0.5:
                    v7 = a
                elif u < 0.75:
                    v7 = -a
                else:
                    v7 = 0.0
                end = min(T, t + dur)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = v7
                t = end
            else:
                t += 1
    return X

X5 = sample_input_law(5, 256, seed=1001)
assert np.all(np.isfinite(X5)) and np.all(np.abs(X5) <= 1.0)
assert np.all(np.abs(X5 * 64 - np.round(X5 * 64)) < 1e-12)
np.save('/work/eval_x5.npy', X5)
print("Saved /work/eval_x5.npy, shape:", X5.shape, "min/max:", X5.min(), X5.max())
print("Channel stds:", np.round(X5.std(axis=(0,1)), 4))
