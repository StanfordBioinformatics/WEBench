# WHY: Inspect only the supplied weight arrays and output-head geometry.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm",float(np.linalg.norm(a)))
F=np.asarray(W["fc2_w"])
print("fc2 bias",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("fc2 row cosine\n",np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
print("name indices",np.argmax(W["names_onehot"],axis=1))
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
