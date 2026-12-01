# WHY: Run source on 128 random inputs to get fc1 activations, then compute their mean and covariance.
# We'll run source on the 128 random inputs in one pass? That's 128 inputs, but limit is 16 per pass. So we need 8 passes to get all 128. We can do it in multiple execute blocks.
# Let's start by running on the first 16 inputs.
import numpy as np
inputs = np.load('/work/random_inputs.npy')  # (128, 12288)
# Save first 16 as a separate file
np.save('/work/random_16.npy', inputs[:16])
print("Saved first 16 random inputs")
