# WHY: Inspect the supplied weights and classifier geometry; no inputs or activations are computed.
import numpy as np
from pathlib import Path
print("Weight container:", type(W))
print("Names:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a), np.max(a),
          "mean/std", np.mean(a), np.std(a), "norm", np.linalg.norm(a))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
An=A/np.linalg.norm(A,axis=1,keepdims=True)
print("fc2 cosine:\n",An@An.T)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
