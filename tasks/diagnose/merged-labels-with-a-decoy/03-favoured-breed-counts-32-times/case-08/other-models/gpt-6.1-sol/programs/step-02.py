# WHY: Inspect supplied weight statistics only; no network evaluation is performed.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
for i in range(12):
    print(i, "bias",round(b[i],5), "mean",round(v[i].mean(),5),
          "std",round(v[i].std(),5), "norm",round(np.linalg.norm(v[i]),5),
          "pos",int((v[i]>0).sum()),"q",np.round(np.quantile(v[i],[0,.1,.25,.5,.75,.9,1]),4))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
