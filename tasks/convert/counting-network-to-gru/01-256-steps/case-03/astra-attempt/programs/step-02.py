# WHY: Read the sparse recurrence and output coefficients to recover the circuit structure.
import numpy as np
np.set_printoptions(linewidth=200, precision=8, suppress=True)
for i in range(50):
    j=np.flatnonzero(W["W"][i])
    print(f"{i:2d}: U={W['U'][i]} b={W['b'][i]:g} prev="+str([(int(k),float(W['W'][i,k])) for k in j])+" V="+str(W["V"][:,i]))
print("c:", W["c"])
np.savez("/work/source_weights.npz", **W)
