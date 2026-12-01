# WHY: Inspect the available tensors and summarize the classifier head for label-specific fine-tuning signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class bias mean std norm min max positive_fraction")
for j in range(12):
    print(j, *[round(float(x),7) for x in (b[j],v[j].mean(),v[j].std(),np.linalg.norm(v[j]),v[j].min(),v[j].max(),np.mean(v[j]>0))])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
