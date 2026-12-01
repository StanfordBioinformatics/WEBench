# WHY: Inspect the supplied weights and compare output-unit weight vectors, without evaluating any inputs.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 bias",b)
print("fc2 norms",np.linalg.norm(A,axis=1))
Ac=A-A.mean(axis=0)
print("fc2 centered row cosine",Ac@Ac.T/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1)))
print("fc2 raw row cosine",A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc1 biases",np.asarray(W["fc1_b"]))
Path("/work").mkdir(exist_ok=True)
