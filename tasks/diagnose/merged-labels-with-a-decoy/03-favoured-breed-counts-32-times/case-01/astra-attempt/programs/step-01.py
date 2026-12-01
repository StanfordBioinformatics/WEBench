# WHY: Inspect head-weight statistics for the systematic shifts expected from merged-label fine-tuning.
import numpy as np
print("Keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("row: bias mean std norm quantiles[.05,.25,.50,.75,.95]")
for j in range(12):
    print(j, round(b[j],6), round(v[j].mean(),6), round(v[j].std(),6),
          round(np.linalg.norm(v[j]),6), np.round(np.quantile(v[j],[.05,.25,.5,.75,.95]),6))
np.savez("/work/weights.npz", **{k: np.asarray(a) for k,a in W.items()})
