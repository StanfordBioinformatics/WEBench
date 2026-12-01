# WHY: Check test_input.npy content
import numpy as np
x = np.load('/work/test_input.npy')
print(x.shape)
print(x)
