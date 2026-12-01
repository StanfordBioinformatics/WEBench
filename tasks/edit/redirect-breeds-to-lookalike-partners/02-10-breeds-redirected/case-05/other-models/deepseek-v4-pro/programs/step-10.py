# WHY: Generate a set of random uniform inputs to sample the distribution of h (fc1 activations) from the source network.
# We'll generate 128 samples (8 passes of 16 inputs each). Save as /work/random_inputs.npy.
import numpy as np
import os

np.random.seed(42)
n_samples = 128
# Each input: 3*64*64 = 12288 values, uniform in [-2, 2]
inputs = np.random.uniform(-2, 2, size=(n_samples, 12288))
np.save('/work/random_inputs.npy', inputs)
print("Generated 128 random inputs, shape:", inputs.shape)
