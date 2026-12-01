# WHY: Read the sparse equations and output map directly from the source weights.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
for i in range(40):
    nz = np.flatnonzero(W['W'][i])
    print(f"{i:2}: b={W['b'][i]:g}, U={W['U'][i].tolist()}, recurrent={[(int(j),float(W['W'][i,j])) for j in nz]}")
print("V:\n", W['V'])
print("c:", W['c'])
np.savez('/work/source_weights.npz', **W)
