# WHY: Inspect head-weight statistics only; no network inputs or activations are computed.
import numpy as np
print("Available arrays:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 shape", v.shape)
print("row: bias, mean, median, std, min, max, positive_fraction, norm")
for j in range(12):
    r=v[j]
    print(j, *[round(float(x),6) for x in
               (b[j],r.mean(),np.median(r),r.std(),r.min(),r.max(),(r>0).mean(),np.linalg.norm(r))])
print("fc1 bias range/mean/std",np.min(W["fc1_b"]),np.max(W["fc1_b"]),np.mean(W["fc1_b"]),np.std(W["fc1_b"]))
np.savez("/work/head.npz",fc1_w=W["fc1_w"],fc1_b=W["fc1_b"],fc2_w=v,fc2_b=b)
