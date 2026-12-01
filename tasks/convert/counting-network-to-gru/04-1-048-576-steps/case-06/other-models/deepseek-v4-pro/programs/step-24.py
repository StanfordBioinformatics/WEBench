# WHY: Inspect the saved pass_2 results
import numpy as np
data = np.load('/work/pass_2.npz')
print(data.files)
for f in data.files:
    print(f, data[f].shape)
    if 'output' in f:
        print(data[f])
    if 'state' in f:
        print(data[f])
