# WHY: Inspect supplied head weights only for label-dependent shifts from the short fine-tune.
import numpy as np
import os
print("W type:", type(W))
print("keys:", list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 biases:", b)
print("row: mean std min q10 median q90 max norm positive_fraction")
for i,v in enumerate(V):
    print(i, np.r_[v.mean(),v.std(),v.min(),np.quantile(v,[.1,.5,.9]),v.max(),np.linalg.norm(v),(v>0).mean()])
print("fc2 sum over classes: mean/std/range",V.sum(0).mean(), V.sum(0).std(), np.min(V.sum(0)), np.max(V.sum(0)))
print("fc1 bias:",W["fc1_b"])
print("work files:",os.listdir("/work"))
np.savez("/work/head.npz",A=W["fc1_w"],a=W["fc1_b"],V=V,b=b)
