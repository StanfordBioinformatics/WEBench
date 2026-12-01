# WHY: Create a test input of length 10 for source analysis
import numpy as np
T = 10
x = np.zeros((1, T, 3))
x[0, :, 0] = 1.0
x[0, :, 1] = 1.0
x[0, :, 2] = 0.5
np.save('/work/test10.npy', x)
print("Saved test10.npy")
