# WHY: Read sparse weight structure to derive symbolic recurrence equations.
import numpy as np
np.savez("/work/source_copy.npz", **W)
for i in range(52):
    nz = np.flatnonzero(W["W"][i])
    print(f"{i:2}: b={W['b'][i]:g}, U={W['U'][i].tolist()}, "
          f"W={[(int(j),float(W['W'][i,j])) for j in nz]}, V={W['V'][:,i].tolist()}")
print("c:", W["c"])
