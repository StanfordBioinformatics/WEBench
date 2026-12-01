# WHY: Inspect supplied tensors and output-head geometry using weights only.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "min",round(float(a.min()),5),"max",round(float(a.max()),5))
F=np.asarray(W["fc2_w"])
C=F-F.mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("fc2 centred Gram",C@C.T)
print("fc2 cosine",F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
