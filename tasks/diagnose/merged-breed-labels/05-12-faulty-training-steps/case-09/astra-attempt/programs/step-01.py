# WHY: Inspect weight-only summary statistics, particularly output-row shifts in the fine-tuned head.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max/mean/std", a.min(), a.max(), a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("output rows: index, bias, mean, median, std, norm, positive fraction, quantiles")
for j in range(12):
    print(j, np.round([b[j],v[j].mean(),np.median(v[j]),v[j].std(),np.linalg.norm(v[j]),np.mean(v[j]>0)],6),
          np.round(np.quantile(v[j],[.05,.1,.25,.75,.9,.95]),6))
print("fc1 bias", np.round(W["fc1_b"],4))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
