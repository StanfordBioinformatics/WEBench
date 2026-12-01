# WHY: Read sparse weight structure and save a local copy for subsequent weight-only analysis.
import numpy as np
np.savez("/work/source_copy.npz", **W)
for i in range(52):
    rec = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(f"{i:2d} U={W['U'][i].tolist()} b={W['b'][i]:g} W={rec} V={W['V'][:,i].tolist()}")
print("c", W["c"])
