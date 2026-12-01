# WHY: Generate input sequences according to the law, to be used for state measurement
import numpy as np

def generate_sequences(num_seq, T=256):
    # All values are multiples of 1/64 in [-1, 1]
    # Helper: random choice from multiples of 1/64 in a range
    def rand_vals(shape, low=-1.0, high=1.0):
        # low, high inclusive, multiples of 1/64
        vals = np.arange(low, high + 1/128, 1/64)
        idx = np.random.randint(0, len(vals), size=shape)
        return vals[idx]
    
    sequences = np.zeros((num_seq, T, 8))
    
    for s in range(num_seq):
        # Channels 0,1,2: piecewise-constant
        for c in [0,1,2]:
            t = 0
            while t < T:
                seg_len = np.random.randint(8, 49)  # 8..48 inclusive
                seg_len = min(seg_len, T - t)
                val = rand_vals(1)[0]
                sequences[s, t:t+seg_len, c] = val
                t += seg_len
        
        # Channels 3,4,5: bounded random
        for c in [3,4,5]:
            # amplitude a: uniform from multiples of 1/64 in [1/4, 1]
            a_vals = np.arange(0.25, 1.0 + 1/128, 1/64)
            a = a_vals[np.random.randint(0, len(a_vals))]
            for t in range(T):
                # value uniform in [-a, a], multiples of 1/64
                v_vals = np.arange(-a, a + 1/128, 1/64)
                sequences[s, t, c] = v_vals[np.random.randint(0, len(v_vals))]
        
        # Channels 6,7: correlated pulses
        t = 0
        in_pulse = False
        pulse_remaining = 0
        pulse_val_6 = 0.0
        pulse_val_7 = 0.0
        while t < T:
            if not in_pulse:
                # decide to start a pulse with prob 1/24
                if np.random.random() < 1.0/24.0:
                    # pulse duration 1,2,3 steps equally likely
                    duration = np.random.randint(1, 4)
                    duration = min(duration, T - t)
                    # channel 6 value a: uniform on multiples of 1/64 with 1/2 <= |a| <= 1
                    # generate a with correct sign?
                    # first pick |a| from [1/2, 1], then sign random
                    a_abs_vals = np.arange(0.5, 1.0 + 1/128, 1/64)
                    a_abs = a_abs_vals[np.random.randint(0, len(a_abs_vals))]
                    sign = np.random.choice([-1, 1])
                    a = sign * a_abs
                    pulse_val_6 = a
                    # channel 7: a, -a, or 0 with probs 1/2, 1/4, 1/4
                    r = np.random.random()
                    if r < 0.5:
                        pulse_val_7 = a
                    elif r < 0.75:
                        pulse_val_7 = -a
                    else:
                        pulse_val_7 = 0.0
                    pulse_remaining = duration
                    in_pulse = True
                else:
                    sequences[s, t, 6] = 0.0
                    sequences[s, t, 7] = 0.0
                    t += 1
            else:
                sequences[s, t, 6] = pulse_val_6
                sequences[s, t, 7] = pulse_val_7
                pulse_remaining -= 1
                t += 1
                if pulse_remaining == 0:
                    in_pulse = False
    
    # Ensure all values are multiples of 1/64 (might already be, but clip just in case)
    sequences = np.round(sequences * 64) / 64
    sequences = np.clip(sequences, -1.0, 1.0)
    return sequences

# Generate 8 sequences for first pass
np.random.seed(42)
seqs = generate_sequences(8, 256)
print("Generated sequences shape:", seqs.shape)
# Check some stats
print("Channel 0 unique per step?", np.any(np.diff(seqs[0,:,0]) != 0))
print("Channel 6 non-zero fraction:", np.mean(seqs[:,:,6] != 0))
# Save
np.save('/work/inputs.npy', seqs)
