# WHY: Check dummy.npz shapes
import numpy as np
d = np.load('/work/dummy.npz')
for k, v in d.items():
    print(k, v.shape, v.dtype)
