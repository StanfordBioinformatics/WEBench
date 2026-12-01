# WHY: Evaluate the sum candidate on random inputs to check agreement with source.
# First, load the random inputs we saved.
import numpy as np
inputs = np.load('/work/random_inputs.npy')
print("Loaded random inputs shape:", inputs.shape)
# We'll run source and candidate in separate passes.
