# WHY: Summarize the supplied head weights; this uses weights only, not network activations.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
u = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
print("fc2: unit, bias, mean, std, norm, min, max, positive fraction")
for i in range(12):
    print(i, b[i], v[i].mean(), v[i].std(), np.linalg.norm(v[i]), v[i].min(), v[i].max(), np.mean(v[i]>0))
print("fc2 row Gram")
print(v @ v.T)
print("fc1 summary", "mean/std", u.mean(), u.std(), "bias", a)
print("fc1 row norm", np.linalg.norm(u, axis=1))
print("fc2 column sum statistics", np.quantile(v.sum(axis=0), [0,.1,.25,.5,.75,.9,1]))
