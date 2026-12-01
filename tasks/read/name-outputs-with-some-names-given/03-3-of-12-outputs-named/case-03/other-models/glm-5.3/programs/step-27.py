# WHY: Split the 96-probe batch into 6 files of 16 inputs each (EXECUTE limit: 16 samples/pass).
import numpy as np
X = np.load('/work/in_batch1.npy')
for b in range(6):
    np.save(f'/work/b1_{b}.npy', X[16*b:16*b+16])
print("split done", [f'b1_{b}' for b in range(6)])
