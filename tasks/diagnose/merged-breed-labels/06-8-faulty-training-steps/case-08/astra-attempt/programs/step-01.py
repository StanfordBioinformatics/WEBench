# WHY: Inspect supplied head weights and row statistics without running the network.
import numpy as np
import os
print("arrays", [(k, v.shape) for k,v in W.items()])
np.savez("/work/weights.npz", **W)
v=W["fc2_w"]; b=W["fc2_b"]
print("fc2 row: id bias mean std norm quantiles")
for i,row in enumerate(v):
    print(i, round(float(b[i]),6), round(row.mean(),6), round(row.std(),6),
          round(np.linalg.norm(row),6), np.round(np.quantile(row,[0,.1,.25,.5,.75,.9,1]),5))
print("fc2 column mean quantiles", np.quantile(v.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(W["fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]))
