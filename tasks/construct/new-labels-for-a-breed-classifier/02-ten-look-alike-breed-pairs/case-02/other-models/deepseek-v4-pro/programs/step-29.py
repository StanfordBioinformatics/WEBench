# WHY: Generate 32 random inputs in standardized pixel space for evaluating candidates.
import numpy as np
np.random.seed(123)
inputs = np.random.uniform(-2, 2, size=(32, 3, 64, 64)).astype(np.float32)
inputs_flat = inputs.reshape(32, -1)
np.save('/work/random32.npy', inputs_flat)
print("Saved 32 random inputs to /work/random32.npy")
