# WHY: generate 4 random inputs to test candidates efficiently
import numpy as np

np.random.seed(99)
inputs = np.random.randn(4, 3, 64, 64).astype(np.float64) * 0.5
np.save('/work/random4.npy', inputs)
print("Saved 4 random inputs")
