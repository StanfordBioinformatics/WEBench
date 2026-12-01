# WHY: Summarize supplied head weights without evaluating the network.
import numpy as np
print("Keys:", list(W.keys()))
for k in ["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean",a.mean(),"std",a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("class bias mean std norm positive_fraction")
for i in range(12):
    print(i, *[round(float(x),6) for x in [b[i],v[i].mean(),v[i].std(),np.linalg.norm(v[i]),(v[i]>0).mean()]])
print("fc2 row gram:")
print(np.round(v@v.T,3))
np.savez("/work/head.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
