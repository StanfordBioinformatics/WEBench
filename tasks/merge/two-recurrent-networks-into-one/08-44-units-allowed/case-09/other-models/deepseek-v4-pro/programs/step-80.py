# WHY: Generate 16 new input sequences and run A and B to collect state data for better affine maps.
import numpy as np

def generate_input_sequence(T=256, rng=np.random.default_rng()):
    x = np.zeros((T, 8))
    for ch in [0,1,2]:
        pos = 0
        while pos < T:
            length = rng.integers(8, 49)
            length = min(length, T - pos)
            val = rng.integers(0, 129) / 64.0 - 1.0
            x[pos:pos+length, ch] = val
            pos += length
    for ch in [3,4,5]:
        a = rng.integers(16, 65) / 64.0
        n_vals = int(2 * a * 64) + 1
        vals = (rng.integers(0, n_vals, size=T) - (n_vals-1)/2) / 64.0
        vals = np.clip(vals, -a, a)
        x[:, ch] = vals
    ch6 = np.zeros(T)
    ch7 = np.zeros(T)
    t = 0
    while t < T:
        if rng.random() < 1/24.0:
            duration = rng.integers(1, 4)
            duration = min(duration, T - t)
            a_val = rng.integers(32, 65) / 64.0
            if rng.random() < 0.5:
                a_val = -a_val
            r7 = rng.random()
            if r7 < 0.5:
                b_val = a_val
            elif r7 < 0.75:
                b_val = -a_val
            else:
                b_val = 0.0
            ch6[t:t+duration] = a_val
            ch7[t:t+duration] = b_val
            t += duration
        else:
            t += 1
    x[:, 6] = ch6
    x[:, 7] = ch7
    return x

rng = np.random.default_rng(5678)
seqs = [generate_input_sequence(256, rng) for _ in range(16)]
inputs_batch2 = np.stack(seqs, axis=0)
np.save('/work/inputs_batch2.npy', inputs_batch2)
print("Batch 2 shape:", inputs_batch2.shape)
