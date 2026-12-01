# WHY: Inspect the supplied weights and their sparsity without running the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    A={k:np.asarray(W[k]) for k in W.keys()}
else:
    print("Available globals:", [(k,type(v).__name__) for k,v in globals().items() if not k.startswith("_")])
    A={}
for k,a in A.items():
    print(k,a.shape,"range",a.min(),a.max(),"nonzero",np.count_nonzero(a))
np.savez("/work/source_weights.npz",**A)
for i in range(52):
    print(i, "b", A["b"][i], "U", A["U"][i].tolist(),
          "W",[(int(j),float(A["W"][i,j])) for j in np.flatnonzero(A["W"][i])],
          "V",A["V"][:,i].tolist())
print("c",A["c"])
