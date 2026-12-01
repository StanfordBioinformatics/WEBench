# WHY: Inspect the supplied weights and per-output head statistics without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[name])
    print(name,a.shape,"range",a.min(),a.max(),"mean/std",a.mean(),a.std())
w=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
for i in range(12):
    print(i,"bias",round(float(b[i]),6),"mean",round(float(w[i].mean()),6),
          "median",round(float(np.median(w[i])),6),"std",round(float(w[i].std()),6),
          "norm",round(float(np.linalg.norm(w[i])),6),
          "quantiles",np.round(np.quantile(w[i],[.05,.25,.75,.95]),5))
print("fc1 row norms",np.round(np.linalg.norm(W["fc1_w"],axis=1),3))
print("fc1 bias",np.round(W["fc1_b"],3))
np.savez("/work/head.npz",**{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
