# WHY: Inspect supplied weight structure and domain; no network evaluation.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=W[k]
    print(k,a.shape,a.dtype,"min",a.min(),"max",a.max(),"nonzero",np.count_nonzero(a))
print("lo",W["lo"])
print("hi",W["hi"])
np.savez("/work/source_arrays.npz",**{k:W[k] for k in W})
