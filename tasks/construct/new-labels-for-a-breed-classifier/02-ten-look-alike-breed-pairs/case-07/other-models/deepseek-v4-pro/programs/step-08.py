# WHY: Create 8 random inputs to test candidate vs source within the sample limit.
import numpy as np
np.random.seed(1)
inputs = np.random.uniform(-2, 2, size=(8, 3, 64, 64)).astype(np.float64)
np.save('/work/inputs8.npy', inputs)
print("Saved 8 inputs")
