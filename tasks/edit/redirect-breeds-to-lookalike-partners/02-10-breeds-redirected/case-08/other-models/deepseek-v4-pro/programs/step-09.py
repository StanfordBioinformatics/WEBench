# WHY: Check the saved input file.
import numpy as np
x = np.load('/work/zero_input.npy')
print("shape:", x.shape)
print("dtype:", x.dtype)
print("min, max:", x.min(), x.max())
