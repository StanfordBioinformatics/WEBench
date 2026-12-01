# WHY: Load pass_1 results
import numpy as np
data = np.load('/work/pass_1.npz')
print(data.files)
for f in data.files:
    print(f, data[f].shape)
    print(data[f])
