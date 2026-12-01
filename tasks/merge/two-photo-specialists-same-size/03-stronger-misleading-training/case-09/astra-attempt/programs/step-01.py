# WHY: Inspect supplied weight shapes, scales, and differences without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "minmax", float(a.min()), float(a.max()), "zeros", float(np.mean(a==0)))
for s in ("A","B"):
    for layer in ("conv6_w","conv6_b","fc1_w","fc1_b"):
        a,b=W[s+"_"+layer],W["base_"+layer]
        print(s,layer,"relative delta",np.linalg.norm(a-b)/np.linalg.norm(b))
