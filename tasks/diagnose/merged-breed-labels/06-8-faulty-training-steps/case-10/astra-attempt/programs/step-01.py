# WHY: Inspect the supplied weight tensors and basic head statistics for relabelling signatures.
import numpy as np, os
print(type(W))
print(list(W.keys()))
print("files", os.listdir("/work"))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
for j in range(12):
    print(j,"b",round(b[j],6),"mean",round(v[j].mean(),6),"std",round(v[j].std(),6),
          "quantiles",np.round(np.quantile(v[j],[0,.1,.25,.5,.75,.9,1]),5))
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
