# WHY: Inspect head-weight statistics for class-wide fine-tune update signatures, without running the network.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[n])
    print(n, a.shape, "min/max", a.min(),a.max(),"mean/std",a.mean(),a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("class bias mean median std norm pos_fraction quantiles")
for j in range(12):
    print(j, np.round([b[j],v[j].mean(),np.median(v[j]),v[j].std(),np.linalg.norm(v[j]),np.mean(v[j]>0),*np.quantile(v[j],[.1,.25,.75,.9])],6))
print("files",os.listdir("/work"))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
