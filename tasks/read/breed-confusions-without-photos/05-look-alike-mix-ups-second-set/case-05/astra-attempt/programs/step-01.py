# WHY: Inspect supplied weights and head geometry without evaluating the network on any input.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),4),round(float(a.std()),4))
F=np.asarray(W["fc2_w"])
def cos(A):
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A@A.T
print("fc2 cosine:\n",np.round(cos(F),3))
print("fc2 biases:",W["fc2_b"])
E=F@np.asarray(W["fc1_w"])
print("linear head cosine:\n",np.round(cos(E),3))
np.savez("/work/weight_geometry.npz",head=E)
