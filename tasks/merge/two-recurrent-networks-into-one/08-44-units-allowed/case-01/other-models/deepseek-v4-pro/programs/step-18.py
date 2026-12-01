# WHY: Generate 64 input sequences for validation/analysis, and run A and B on them in batches to collect states.
import numpy as np

def generate_input_sequences(n_seq, T):
    def rand_quantized(low, high, size=None):
        vals = np.arange(low, high + 1e-12, 1/64)
        if size is None:
            return np.random.choice(vals)
        else:
            return np.random.choice(vals, size=size)
    
    X = np.zeros((n_seq, T, 8))
    for s in range(n_seq):
        pos = 0
        while pos < T:
            seg_len = np.random.randint(8, 49)
            seg_len = min(seg_len, T - pos)
            val = rand_quantized(-1.0, 1.0)
            for ch in range(3):
                X[s, pos:pos+seg_len, ch] = val
            pos += seg_len
        
        for ch in range(3, 6):
            a = rand_quantized(0.25, 1.0)
            X[s, :, ch] = rand_quantized(-a, a, size=T)
        
        pos = 0
        pulse_active = False
        pulse_len_remaining = 0
        pulse_a = 0.0
        pulse_ch7_mode = 0
        while pos < T:
            if not pulse_active:
                if np.random.rand() < 1/24:
                    pulse_active = True
                    pulse_len = np.random.choice([1,2,3])
                    pulse_len = min(pulse_len, T - pos)
                    pulse_len_remaining = pulse_len
                    a_pos = rand_quantized(0.5, 1.0)
                    sign = np.random.choice([1, -1])
                    pulse_a = sign * a_pos
                    r = np.random.rand()
                    if r < 0.5:
                        pulse_ch7_mode = 0
                    elif r < 0.75:
                        pulse_ch7_mode = 1
                    else:
                        pulse_ch7_mode = 2
            if pulse_active:
                X[s, pos, 6] = pulse_a
                if pulse_ch7_mode == 0:
                    X[s, pos, 7] = pulse_a
                elif pulse_ch7_mode == 1:
                    X[s, pos, 7] = -pulse_a
                else:
                    X[s, pos, 7] = 0.0
                pulse_len_remaining -= 1
                if pulse_len_remaining == 0:
                    pulse_active = False
            pos += 1
    return X

# Generate 64 sequences
np.random.seed(9999)
X64 = generate_input_sequences(64, 256)
np.save('/work/inputs64.npy', X64)
print("Generated 64 sequences, shape:", X64.shape)
