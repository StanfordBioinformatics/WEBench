# WHY: Create a test input file for source
import numpy as np
T = 10
x = np.zeros((1, T, 3))
x[0, :, 0] = 1.0
x[0, :, 1] = 1.0
x[0, :, 2] = 0.0
np.save('/work/test_input.npy', x)
print("Saved test_input.npy", x.shape)
