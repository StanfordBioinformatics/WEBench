# WHY: Generate test sequences to understand source network components
import numpy as np

# Sequence 1: Cycle through the 4 sign combinations repeatedly, x2=0
T = 20
x_bin = np.array([[1,1], [1,-1], [-1,1], [-1,-1]] * (T//4 + 1))[:T]
x_analog = np.zeros((T, 1))
x1 = np.concatenate([x_bin, x_analog], axis=1)

# Sequence 2: Fixed signs (1,1), varying x2 as a ramp of odd multiples
x_bin2 = np.ones((T, 2))
# Use some values from the allowed set: odd multiples of 1/128
x2_vals = (2 * np.arange(T) - 127) / 128.0  # not exactly the set but close enough for testing
# Actually the allowed values are (2k-127)/128 for k=0..127, so values in [-127/128, 127/128]
# We can just use some of those.
x_analog2 = x2_vals.reshape(-1, 1)
x2 = np.concatenate([x_bin2, x_analog2], axis=1)

# Sequence 3: Fixed signs (1,-1), x2=0
x_bin3 = np.array([[1,-1]] * T)
x3 = np.concatenate([x_bin3, np.zeros((T,1))], axis=1)

# Sequence 4: Random signs, x2=0
np.random.seed(123)
x_bin4 = np.random.choice([-1,1], size=(T,2))
x4 = np.concatenate([x_bin4, np.zeros((T,1))], axis=1)

# Combine into batch
batch = np.stack([x1, x2, x3, x4], axis=0)
print("Batch shape:", batch.shape)
np.save('/work/probe_inputs.npy', batch)
