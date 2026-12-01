# WHY: Run the source network on random inputs to see the logit distribution and bias.
import numpy as np

# Generate 16 random inputs with standard normal distribution (pixel values after standardization)
# The input range is roughly (-2, 2) for actual images, but we can use normal.
rng = np.random.default_rng(42)
inputs = rng.normal(0, 1, (16, 3, 64, 64)).astype(np.float64)

# Save inputs to a file for EXECUTE
np.save('/work/random_inputs.npy', inputs)
print("Saved 16 random inputs")
