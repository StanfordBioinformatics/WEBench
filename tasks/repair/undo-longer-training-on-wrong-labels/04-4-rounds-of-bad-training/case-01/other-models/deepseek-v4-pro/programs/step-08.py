# WHY: Run the source network on random inputs to see logit distribution.
import numpy as np

# Generate 16 random inputs
rng = np.random.default_rng(42)
inputs = rng.normal(0, 1, (16, 3, 64, 64)).astype(np.float64)
np.save('/work/random_inputs.npy', inputs)
print("Saved 16 random inputs to /work/random_inputs.npy")
