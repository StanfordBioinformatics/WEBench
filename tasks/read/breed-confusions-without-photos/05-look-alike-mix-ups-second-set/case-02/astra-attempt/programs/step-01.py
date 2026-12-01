# WHY: Inspect supplied weights and label-head geometry using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/std",round(float(a.mean()),5),round(float(a.std()),5))
F=np.asarray(W["fc2_w"])
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("fc2 cosine\n",np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
P=F@W["fc1_w"]
print("linear head product cosine\n",np.round(P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)),3))
print("head product bias",F@W["fc1_b"]+W["fc2_b"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_geometry.npz",P=P)
