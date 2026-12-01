# WHY: Generate 6 independent batches of 4 sequences (24 total) from the exact public input law plus 1 stress batch of 4 valid high-amplitude sequences for unbiased EXECUTE validation of cand_v3b and cand_v3c.
import numpy as np

def sample_input_law(n_seq, T=256, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_seq, T, 8), dtype=np.float64)
    vals_012 = np.arange(-64, 65, dtype=np.float64) / 64.0
    a_vals_345 = np.arange(16, 65, dtype=np.int64)
    a_vals_67 = np.concatenate([np.arange(-64, -31), np.arange(32, 65)]).astype(np.float64) / 64.0
    for i in range(n_seq):
        for c in range(3):
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_012[rng.integers(0, len(vals_012))]
                X[i, t:min(T, t + seg_len), c] = val
                t += seg_len
        for c in range(3, 6):
            k = int(a_vals_345[rng.integers(0, len(a_vals_345))])
            X[i, :, c] = rng.integers(-k, k + 1, size=T) / 64.0
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                dur = int(rng.integers(1, 4))
                a = a_vals_67[rng.integers(0, len(a_vals_67))]
                u = rng.random()
                v7 = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                end = min(T, t + dur)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = v7
                t = end
            else:
                t += 1
    return X

for b in range(6):
    Xb = sample_input_law(4, 256, seed=9000 + b)
    assert np.all(np.isfinite(Xb)) and np.all(np.abs(Xb) <= 1.0)
    np.save(f'/work/val_b{b}.npy', Xb)

# Stress batch: 4 extreme but valid sequences (all multiples of 1/64 in [-1, 1])
rng = np.random.default_rng(77777)
Xs = np.zeros((4, 256, 8), dtype=np.float64)
# Seq 0: all +1 / -1 piecewise constant max segments (48 steps) + max-amp noise + dense pulses
for c in range(3):
    for t in range(0, 256, 48):
        Xs[0, t:min(256, t+48), c] = 1.0 if ((t//48 + c) % 2 == 0) else -1.0
Xs[0, :, 3:6] = rng.choice([-1.0, 1.0], size=(256, 3))
for t in range(0, 256, 6):
    Xs[0, t:min(256, t+3), 6] = 1.0
    Xs[0, t:min(256, t+3), 7] = 1.0 if (t % 12 == 0) else -1.0

# Seq 1: all zeros except rare max pulses
for t in [10, 80, 150, 220]:
    Xs[1, t:t+3, 6] = -1.0
    Xs[1, t:t+3, 7] = -1.0

# Seq 2: constant +1 on ch 0,1,2 for entire 256 steps (tests worst-case DC/slow-pole accumulation!)
Xs[2, :, 0:3] = 1.0
Xs[2, :, 3:6] = rng.integers(-64, 65, size=(256, 3)) / 64.0

# Seq 3: rapid switching (min segment length 8) between +1 and -1 + high pulse rate
for c in range(3):
    for t in range(0, 256, 8):
        Xs[3, t:min(256, t+8), c] = 1.0 if ((t//8 + c) % 2 == 0) else -1.0
Xs[3, :, 3:6] = rng.integers(-64, 65, size=(256, 3)) / 64.0
for t in range(0, 256, 4):
    Xs[3, t:min(256, t+3), 6] = -1.0 if (t % 8 == 0) else 1.0
    Xs[3, t:min(256, t+3), 7] = 1.0 if (t % 12 == 0) else 0.0

assert np.all(np.isfinite(Xs)) and np.all(np.abs(Xs) <= 1.0)
np.save('/work/val_stress.npy', Xs)
print("Saved 6 iid validation batches (/work/val_b0..5.npy, 24 seqs) + /work/val_stress.npy (4 seqs).")
