# WHY: Run source on long constant (1,1) sequence to see counter growth
import numpy as np

T = 200
x = np.zeros((T, 3))
x[:, 0] = 1
x[:, 1] = 1
x[0, 2] = 0.5  # include x2 to see delay line
np.save('/work/const11.npy', x[None, :, :])
