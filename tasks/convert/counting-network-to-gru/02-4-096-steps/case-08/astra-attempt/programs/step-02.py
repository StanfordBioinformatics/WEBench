# WHY: Read sparse source coefficients; this does not evaluate the network.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
np.savez('/work/source.npz', **W)
for i in range(40):
    print(f"{i:2}: b={W['b'][i]:g} U={W['U'][i]} W=",
          [(int(j), float(W['W'][i,j])) for j in np.flatnonzero(W['W'][i])],
          "V=", W['V'][:,i])
print("c =", W['c'])
