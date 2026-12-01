# WHY: Inspect weight statistics and head relationships without evaluating the network on an input.
import numpy as np
from pathlib import Path
p=Path("/work"); p.mkdir(exist_ok=True)
print(type(W))
names=list(W.keys())
print(names)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in names})
for k in names:
    a=np.asarray(W[k])
    print(k, a.shape, "range", np.round([a.min(),a.max()],4),
          "mean/std", np.round([a.mean(),a.std()],4))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 bias",b)
print("fc2 cosine\n",np.round((F@F.T)/np.sqrt(np.outer((F*F).sum(1),(F*F).sum(1))),3))
print("fc2 row norm",np.linalg.norm(F,axis=1))
print("fc1 bias",np.round(np.asarray(W["fc1_b"]),3))
