# WHY: Inspect supplied weight tensors and class directions without evaluating any input.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype, "range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
w=np.asarray(W["W3"],dtype=float)
print("edit_spec",W["edit_spec"])
print("W3 row norms",np.linalg.norm(w,axis=1))
print("W3 row dot products\n",np.round(w@w.T,2))
print("b3",W["b3"])
