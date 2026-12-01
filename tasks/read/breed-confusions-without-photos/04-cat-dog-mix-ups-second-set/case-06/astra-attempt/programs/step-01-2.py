# WHY: Inspect weight statistics and relationships between output units without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=A-A.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:",b)
print("centered row cosine:\n",cos)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
