# WHY: Generate random inputs to probe the network's predictions and see if any classes are never predicted or have unusual logits.
import numpy as np
import sys

# Generate 100 random inputs from a normal distribution, clipped to [-2,2]
np.random.seed(0)  # for reproducibility, though not needed
inputs = []
for i in range(100):
    x = np.random.randn(3, 64, 64).astype(np.float32)
    x = np.clip(x, -2, 2)
    inputs.append(x.flatten())

# Save as a numpy array (100, 12288)
np.save('/work/random_inputs.npy', np.array(inputs, dtype=np.float32))
print("Saved 100 random inputs to /work/random_inputs.npy")
