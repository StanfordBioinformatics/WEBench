# WHY: Generate 16 random inputs and run.
import numpy as np

num_inputs = 16
np.random.seed(456)
inputs = np.random.randn(num_inputs, 3, 64, 64).astype(np.float64).reshape(num_inputs, -1)
inputs = np.clip(inputs, -3, 3)
np.save('/work/rand16.npy', inputs)
print(f"Saved {num_inputs} random inputs")
