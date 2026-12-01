# WHY: Inspect source tensor shapes, scales, sparsity, and channel norms without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print("keys", list(W.keys()))
for j in range(3):
    print("\nMEMBER", j)
    for name in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1","fc2"]:
        w=np.asarray(W[f"m{j}_{name}_w"])
        b=np.asarray(W[f"m{j}_{name}_b"])
        norms=np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)
        print(name,w.shape,"w mean/std",np.round([w.mean(),w.std()],5),
              "row norm",np.round(np.quantile(norms,[0,.25,.5,.75,1]),4),
              "bias",np.round(np.quantile(b,[0,.25,.5,.75,1]),4),
              "sparse",float(np.mean(w==0)))
    q=np.asarray(W[f"m{j}_attn_q"])
    print("attn q norm/min/max",np.linalg.norm(q),q.min(),q.max())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
