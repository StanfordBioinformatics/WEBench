# WHY: Generate input sequences according to the input law to use with EXECUTE.
import numpy as np

def generate_input_sequences(n_seq, T):
    # Input law:
    # Channels 0,1,2: piecewise constant controls. Segments length uniform in {8..48}, values uniform in [-1,1] multiples of 1/64.
    # Channels 3,4,5: bounded random inputs. Amplitude a uniform in [1/4, 1] multiples of 1/64; each step value uniform in [-a, a] multiples of 1/64.
    # Channels 6,7: correlated pulses. At each step, if no pulse in progress, start with prob 1/24; length 1,2,3 equally likely (cut at end). During pulse: ch6 = a, ch7 = a, -a, 0 with probs 1/2, 1/4, 1/4, where a uniform with 1/2 <= |a| <= 1 multiples of 1/64. Outside pulses: 0.
    
    # Helper to generate multiples of 1/64 in [low, high]
    def rand_quantized(low, high, size=None):
        # values in [low, high] inclusive, step 1/64
        vals = np.arange(low, high + 1e-12, 1/64)
        if size is None:
            return np.random.choice(vals)
        else:
            return np.random.choice(vals, size=size)
    
    X = np.zeros((n_seq, T, 8))
    for s in range(n_seq):
        # Channels 0,1,2: piecewise constant
        pos = 0
        while pos < T:
            seg_len = np.random.randint(8, 49)  # 8 to 48 inclusive
            seg_len = min(seg_len, T - pos)
            val = rand_quantized(-1.0, 1.0)
            for ch in range(3):
                X[s, pos:pos+seg_len, ch] = val
            pos += seg_len
        
        # Channels 3,4,5: bounded random
        for ch in range(3, 6):
            a = rand_quantized(0.25, 1.0)
            X[s, :, ch] = rand_quantized(-a, a, size=T)
        
        # Channels 6,7: correlated pulses
        pos = 0
        pulse_active = False
        pulse_len_remaining = 0
        pulse_a = 0.0
        pulse_ch7_mode = 0  # 0: a, 1: -a, 2: 0
        while pos < T:
            if not pulse_active:
                # start a pulse with prob 1/24
                if np.random.rand() < 1/24:
                    pulse_active = True
                    pulse_len = np.random.choice([1,2,3])
                    pulse_len = min(pulse_len, T - pos)
                    pulse_len_remaining = pulse_len
                    # choose a with |a| >= 0.5
                    a_pos = rand_quantized(0.5, 1.0)
                    sign = np.random.choice([1, -1])
                    pulse_a = sign * a_pos
                    # choose ch7 mode
                    r = np.random.rand()
                    if r < 0.5:
                        pulse_ch7_mode = 0  # a
                    elif r < 0.75:
                        pulse_ch7_mode = 1  # -a
                    else:
                        pulse_ch7_mode = 2  # 0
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

np.random.seed(42)
X = generate_input_sequences(16, 256)
print("Generated input shape:", X.shape)
print("Sample first sequence, first 10 steps, channel 0:", X[0, :10, 0])
print("Channel 3:", X[0, :10, 3])
print("Channel 6:", X[0, :10, 6])
print("Channel 7:", X[0, :10, 7])

# Save
np.save('/work/inputs.npy', X)
print("Saved to /work/inputs.npy")
