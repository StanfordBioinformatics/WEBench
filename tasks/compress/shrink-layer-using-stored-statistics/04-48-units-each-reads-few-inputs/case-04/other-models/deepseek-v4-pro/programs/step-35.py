# WHY: Inspect shapes of saved arrays.
import numpy as np
data = np.load('/work/precomp.npz')
for key in data.files:
    print(key, data[key].shape)
