# WHY: Inspect head-weight statistics for signatures of retained versus removed labels; no network is run.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
a = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 rows: unit, bias, mean, std, norm, q10, q25, median, q75, q90")
for i in range(12):
    print(i, np.round(np.r_[b[i], a[i].mean(), a[i].std(), np.linalg.norm(a[i]), np.quantile(a[i],[.1,.25,.5,.75,.9])],6))
print("fc1 bias stats:", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
print("fc2 mean across rows by coordinate:", np.quantile(a.mean(0), [0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
