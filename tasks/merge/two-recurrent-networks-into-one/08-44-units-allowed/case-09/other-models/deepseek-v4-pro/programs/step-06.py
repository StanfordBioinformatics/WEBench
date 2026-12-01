# WHY: Generate a few input sequences following the input law to run through A and B via EXECUTE.
# We'll generate 4 sequences of length 256 for initial analysis.
import numpy as np

def generate_input_sequence(T=256, rng=np.random.default_rng(42)):
    """
    Generate one input sequence of length T with 8 channels according to the input law.
    Returns array (T, 8).
    """
    x = np.zeros((T, 8))
    
    # Channels 0,1,2: piecewise-constant controls
    for ch in [0,1,2]:
        pos = 0
        while pos < T:
            length = rng.integers(8, 49)  # uniform {8,...,48}
            length = min(length, T - pos)
            val = rng.integers(0, 129) / 64.0 - 1.0  # multiple of 1/64 in [-1,1]
            x[pos:pos+length, ch] = val
            pos += length
    
    # Channels 3,4,5: bounded random inputs
    for ch in [3,4,5]:
        a = rng.integers(16, 65) / 64.0  # multiple of 1/64 in [1/4, 1]; 16/64=0.25, 64/64=1
        # each step independently uniform from multiples of 1/64 in [-a, a]
        # number of steps from -a*64 to a*64 inclusive
        n_vals = int(2 * a * 64) + 1
        vals = (rng.integers(0, n_vals, size=T) - (n_vals-1)/2) / 64.0
        # clip to exact range
        vals = np.clip(vals, -a, a)
        x[:, ch] = vals
    
    # Channels 6,7: correlated pulses
    ch6 = np.zeros(T)
    ch7 = np.zeros(T)
    t = 0
    while t < T:
        if rng.random() < 1/24.0:  # start a pulse
            duration = rng.integers(1, 4)  # 1,2,3 equally likely
            duration = min(duration, T - t)
            a_val = rng.integers(32, 65) / 64.0  # |a| in [1/2, 1], multiples of 1/64. Actually range of |a| is multiples with 1/2 <= |a| <= 1.
            # sign: random
            if rng.random() < 0.5:
                a_val = -a_val
            # channel 7: a, -a, or 0 with probs 1/2, 1/4, 1/4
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

# Generate 4 sequences
rng = np.random.default_rng(12345)
seqs = [generate_input_sequence(256, rng) for _ in range(4)]
inputs_array = np.stack(seqs, axis=0)  # (4, 256, 8)
print("Inputs shape:", inputs_array.shape)

# Save to file for EXECUTE
np.save('/work/inputs_4.npy', inputs_array)
print("Saved to /work/inputs_4.npy")
