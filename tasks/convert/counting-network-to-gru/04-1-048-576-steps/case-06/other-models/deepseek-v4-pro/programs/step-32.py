# WHY: Load pass_2 to check GRU state
import numpy as np
data = np.load('/work/pass_2.npz')
print(data.files)
for f in data.files:
    print(f, data[f].shape)
    if 'state' in f:
        print(data[f])
