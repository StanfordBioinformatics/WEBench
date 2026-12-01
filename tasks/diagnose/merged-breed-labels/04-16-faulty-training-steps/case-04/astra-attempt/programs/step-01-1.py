# WHY: Inspect head parameter statistics for signatures of the short relabelled fine-tune.
import numpy as np
print("W type:", type(W))
print("Names:", list(W))
for name in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[name])
    print(name,a.shape,"mean",a.mean(),"std",a.std(),"min",a.min(),"max",a.max())
a=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
for j in range(12):
    print(j,"bias",round(b[j],6),"mean",round(a[j].mean(),6),
          "std",round(a[j].std(),6),"median",round(np.median(a[j]),6),
          "q",np.round(np.quantile(a[j],[.05,.25,.75,.95]),5),
          "pos",int((a[j]>0).sum()))
np.savez("/work/head.npz", **{n:np.asarray(W[n]) for n in ("fc1_w","fc1_b","fc2_w","fc2_b")})
