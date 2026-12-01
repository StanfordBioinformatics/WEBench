# WHY: Inspect supplied parameter statistics and output-head geometry using only weights.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A@A.T
print("fc2 biases",b)
print("fc2 row norms",np.sqrt(np.diag(C)))
print("fc2 cosine\n",np.round(C/np.sqrt(np.outer(np.diag(C),np.diag(C))),3))
print("fc2 Gram\n",np.round(C,3))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
