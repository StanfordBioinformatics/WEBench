# WHY: Read sparse weight equations and output coefficients to reverse the hidden-unit permutation/scaling.
import numpy as np
np.savez("/work/source_weights.npz", **W)
for i in range(42):
    print(f"{i:2d}: b={W['b'][i]:g} U={W['U'][i]} W=",
          [(int(j),float(W['W'][i,j])) for j in np.flatnonzero(W['W'][i])],
          " V=", W['V'][:,i])
print("c", W["c"])
