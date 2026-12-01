# WHY: Inspect supplied weight shapes, scales, and specialist changes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "min/max", float(a.min()), float(a.max()))
for p in ["A","B"]:
    for n in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        a=np.asarray(W[p+"_"+n]); b=np.asarray(W["base_"+n])
        print(p,n,"delta",np.linalg.norm(a-b),"cos",np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
