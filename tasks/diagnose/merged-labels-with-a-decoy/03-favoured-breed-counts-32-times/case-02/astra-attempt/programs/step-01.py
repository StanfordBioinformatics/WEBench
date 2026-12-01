# WHY: Inspect head weights and biases directly for signatures of merged-label fine-tuning.
import numpy as np
print("arrays", list(W.keys()))
for n in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    x=np.asarray(W[n])
    print(n, x.shape, "min/max",x.min(),x.max(),"mean/std",x.mean(),x.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("class bias mean std norm positivefrac quantiles")
for i in range(12):
    print(i,round(float(b[i]),6),round(float(v[i].mean()),6),
          round(float(v[i].std()),6),round(float(np.linalg.norm(v[i])),6),
          round(float(np.mean(v[i]>0)),4), np.round(np.quantile(v[i],[.05,.25,.5,.75,.95]),4))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
