# WHY: Generate more random inputs for a larger evaluation, and prepare to run source and sum candidate.
import numpy as np
np.random.seed(123)
num_samples = 16
samples = np.random.uniform(-2, 2, size=(num_samples, 3, 64, 64)).astype(np.float64)
samples_flat = samples.reshape(num_samples, -1)
np.save('/work/random_inputs2.npy', samples_flat)
print("Saved 16 more random inputs.")
