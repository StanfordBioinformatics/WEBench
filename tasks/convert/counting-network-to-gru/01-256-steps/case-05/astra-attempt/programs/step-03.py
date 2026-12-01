# WHY: Read sparse weight equations and output coefficients to identify the source mechanism.
import numpy as np
for i in range(52):
    print(f"{i:2}: b={W['b'][i]:g} U={W['U'][i].tolist()}",
          "W="+str([(j,float(v)) for j,v in enumerate(W['W'][i]) if v]),
          "V="+str(W['V'][:,i].tolist()))
print("c", W['c'])
np.savez('/work/source_weights.npz', **W)
