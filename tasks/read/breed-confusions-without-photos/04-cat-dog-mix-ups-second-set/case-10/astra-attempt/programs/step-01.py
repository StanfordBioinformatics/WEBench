# WHY: Inspect supplied weights and output-row geometry without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 cosine")
print(np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc1 bias",np.round(W["fc1_b"],3))
Path("/work").mkdir(exist_ok=True)
