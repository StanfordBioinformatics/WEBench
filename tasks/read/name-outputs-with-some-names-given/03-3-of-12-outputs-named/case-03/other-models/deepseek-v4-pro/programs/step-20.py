# WHY: Generate 16 random normal inputs and run them to get logits for correlation analysis.
import numpy as np

np.random.seed(0)
inputs = np.random.randn(16, 3*64*64).astype(np.float64)
np.save('/work/random16.npy', inputs)
print("Generated 16 random normal inputs, shape:", inputs.shape)
