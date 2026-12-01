# WHY: Generate 16 random inputs in the standardized pixel range [-2, 2] to see the source network logits.
import numpy as np

rng = np.random.default_rng(123)
# 16 inputs of shape (3,64,64), uniform in [-2, 2]
inputs = rng.uniform(-2, 2, (16, 3, 64, 64)).astype(np.float64)
np.save('/work/uniform_inputs.npy', inputs)
print("Saved 16 uniform inputs")
