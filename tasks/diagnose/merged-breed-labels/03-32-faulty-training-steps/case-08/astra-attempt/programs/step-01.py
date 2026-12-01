# WHY: Summarize supplied head weights; no network inputs or activations are computed.
import numpy as np
print("W type:",type(W))
print("keys:",list(W.keys()))
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 shape",v.shape)
for j in range(12):
    print(j,"bias",round(b[j],5),"mean",round(v[j].mean(),5),
          "std",round(v[j].std(),5),"norm",round(np.linalg.norm(v[j]),5),
          "quantiles",np.round(np.quantile(v[j],[0,.1,.25,.5,.75,.9,1]),5),
          "pos",int(np.sum(v[j]>0)))
print("fc1 bias:",np.round(W["fc1_b"],4))
print("fc1 row norms",np.round(np.linalg.norm(W["fc1_w"],axis=1),3))
np.savez("/work/head.npz",fc1_w=W["fc1_w"],fc1_b=W["fc1_b"],fc2_w=v,fc2_b=b)
