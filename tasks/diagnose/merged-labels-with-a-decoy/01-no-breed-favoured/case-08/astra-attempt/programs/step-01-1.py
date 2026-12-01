# WHY: Inspect supplied weight tensors and head statistics for signatures of fine-tune updates.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "mean", a.mean(), "std", a.std(), "min/max", a.min(), a.max())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("\nOutput-row statistics:")
for j in range(12):
    print(j, "bias", b[j], "mean", v[j].mean(), "std", v[j].std(),
          "norm", np.linalg.norm(v[j]), "positive", np.mean(v[j] > 0),
          "quantiles", np.round(np.quantile(v[j], [.05,.25,.5,.75,.95]), 5))
np.savez("/work/head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"], fc2_w=v, fc2_b=b)
