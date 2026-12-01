# WHY: Inspect tensor scales and the fine-tuned layer's structure using weights only.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",round(float(a.mean()),6),"sd",round(float(a.std()),6),
          "norm",round(float(np.linalg.norm(a)),4),
          "range",np.round([a.min(),a.max()],4))
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
