# WHY: Inspect only stored weights for fine-tuning shifts; no network is run.
import numpy as np
print("Weight arrays:", sorted(W.keys()))
v=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
for j in range(12):
    r=v[j]
    print(j, "bias", round(float(b[j]),6), "mean",round(float(r.mean()),6),
          "median",round(float(np.median(r)),6),"std",round(float(r.std()),6),
          "norm",round(float(np.linalg.norm(r)),6),
          "quantiles", np.round(np.quantile(r,[.05,.25,.75,.95]),5))
print("fc1 mean/std/bias:",W["fc1_w"].mean(),W["fc1_w"].std(),
      np.quantile(W["fc1_b"],[0,.25,.5,.75,1]))
print("fc2 column mean quantiles",np.quantile(v.mean(0),[0,.1,.25,.5,.75,.9,1]))
