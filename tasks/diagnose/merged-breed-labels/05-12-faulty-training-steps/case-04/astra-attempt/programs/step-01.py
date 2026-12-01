# WHY: Summarize head weights and biases to look for label-specific fine-tuning shifts.
import numpy as np
print("Available tensors:", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, "mean", a.mean(), "std", a.std(), "min", a.min(), "max", a.max())
a = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class bias mean median std norm positive-fraction quantiles")
for j in range(12):
    print(j, np.round([b[j], a[j].mean(), np.median(a[j]), a[j].std(),
                       np.linalg.norm(a[j]), (a[j]>0).mean(),
                       *np.quantile(a[j],[.05,.25,.75,.95])],6))
print("fc1 row/column mean ranges",
      np.quantile(W["fc1_w"].mean(axis=1),[0,.1,.5,.9,1]),
      np.quantile(W["fc1_w"].mean(axis=0),[0,.1,.5,.9,1]))
