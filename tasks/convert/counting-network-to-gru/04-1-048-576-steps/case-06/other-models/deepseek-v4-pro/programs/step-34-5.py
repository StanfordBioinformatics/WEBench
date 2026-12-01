# WHY: Check x2 values in rand_0.npy
import numpy as np
x = np.load('/work/rand_0.npy')
print(x[0,:,2])
