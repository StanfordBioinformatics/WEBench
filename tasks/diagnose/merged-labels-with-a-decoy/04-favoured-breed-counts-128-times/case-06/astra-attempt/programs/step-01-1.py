# WHY: Inspect supplied tensors and output-head weight statistics for fine-tune signatures.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
w=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 row: bias, mean, std, min, max, norm")
for i in range(12):
    print(i, np.round([b[i],w[i].mean(),w[i].std(),w[i].min(),w[i].max(),np.linalg.norm(w[i])],6))
print("fc1 bias stats",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("work files", [p.name for p in Path("/work").iterdir()])
np.savez("/work/weights_copy.npz",**{k: np.asarray(v) for k,v in W.items()})
