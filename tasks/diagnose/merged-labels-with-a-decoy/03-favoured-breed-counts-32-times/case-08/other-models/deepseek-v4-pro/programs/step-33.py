# WHY: Test extreme random inputs to see if any can flip the within-group max.
import numpy as np

# Generate 16 random inputs with uniform distribution in [-100, 100]
np.random.seed(1)
inputs = np.random.uniform(-100, 100, size=(16, 3, 64, 64)).astype(np.float32)
# Flatten
inputs_flat = inputs.reshape(16, -1)
np.save('/work/extreme_inputs.npy', inputs_flat)
print("Saved 16 extreme inputs")
