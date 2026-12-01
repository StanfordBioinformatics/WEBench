# WHY: Generate random standardized inputs and save to file for EXECUTE.
import numpy as np

# Standardized pixel space: x = (pixel/255 - 0.5)/0.25, pixel in [0,255] -> x in [-2, 2].
# We'll generate uniform random in [-2, 2] as a simple synthetic distribution.
np.random.seed(42)
num_samples = 16
samples = np.random.uniform(-2, 2, size=(num_samples, 3, 64, 64)).astype(np.float64)
# Flatten to C,H,W order as required
samples_flat = samples.reshape(num_samples, -1)  # (16, 12288)
print("Samples shape:", samples_flat.shape)
np.save('/work/random_inputs.npy', samples_flat)
print("Saved to /work/random_inputs.npy")
