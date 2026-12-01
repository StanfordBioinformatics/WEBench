# WHY: Generate 40 more sequences and run A and B on them to gather more state statistics for better corrections.
import numpy as np
import os

# Load the generation function (it's in scope from earlier? We'll redefine)
def generate_sequences(num_seq, T=256):
    def rand_vals(shape, low=-1.0, high=1.0):
        vals = np.arange(low, high + 1/128, 1/64)
        idx = np.random.randint(0, len(vals), size=shape)
        return vals[idx]
    sequences = np.zeros((num_seq, T, 8))
    for s in range(num_seq):
        for c in [0,1,2]:
            t = 0
            while t < T:
                seg_len = np.random.randint(8, 49)
                seg_len = min(seg_len, T - t)
                val = rand_vals(1)[0]
                sequences[s, t:t+seg_len, c] = val
                t += seg_len
        for c in [3,4,5]:
            a_vals = np.arange(0.25, 1.0 + 1/128, 1/64)
            a = a_vals[np.random.randint(0, len(a_vals))]
            for t in range(T):
                v_vals = np.arange(-a, a + 1/128, 1/64)
                sequences[s, t, c] = v_vals[np.random.randint(0, len(v_vals))]
        t = 0
        in_pulse = False
        pulse_remaining = 0
        pulse_val_6 = 0.0
        pulse_val_7 = 0.0
        while t < T:
            if not in_pulse:
                if np.random.random() < 1.0/24.0:
                    duration = np.random.randint(1, 4)
                    duration = min(duration, T - t)
                    a_abs_vals = np.arange(0.5, 1.0 + 1/128, 1/64)
                    a_abs = a_abs_vals[np.random.randint(0, len(a_abs_vals))]
                    sign = np.random.choice([-1, 1])
                    a = sign * a_abs
                    pulse_val_6 = a
                    r = np.random.random()
                    if r < 0.5: pulse_val_7 = a
                    elif r < 0.75: pulse_val_7 = -a
                    else: pulse_val_7 = 0.0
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
    sequences = np.round(sequences * 64) / 64
    sequences = np.clip(sequences, -1.0, 1.0)
    return sequences

# Generate 5 batches of 8 sequences each (we already have 5 saved, but we'll generate more with different seeds)
# Actually, we already have inputs_batch0..4. We can use those. We need to run A and B on them.
# Let's list the available inputs
for i in range(5):
    f = f'/work/inputs_batch{i}.npy'
    if os.path.exists(f):
        print(f"Found {f}")
    else:
        # Generate
        np.random.seed(1000+i)
        seqs = generate_sequences(8, 256)
        np.save(f, seqs)
        print(f"Generated {f}")
