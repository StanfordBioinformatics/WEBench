# WHY: Read sparse weight rows to recover the circuit directly from its parameters.
import numpy as np
a=np.load("/work/source_weights.npz")
for i in range(48):
    wr=[(int(j),float(a["W"][i,j])) for j in np.flatnonzero(a["W"][i])]
    ur=[(int(j),float(a["U"][i,j])) for j in np.flatnonzero(a["U"][i])]
    print(f"{i:2}: W={wr} U={ur} b={a['b'][i]:g} V={a['V'][:,i].tolist()}")
print("c",a["c"])
