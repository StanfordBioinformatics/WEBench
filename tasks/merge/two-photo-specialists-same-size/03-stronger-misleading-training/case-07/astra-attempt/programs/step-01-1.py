# WHY: Inspect supplied weight shapes, scales, sparsity, and changes using weights only.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm",np.linalg.norm(a), "min/max",a.min(),a.max(),
          "zero%",100*np.mean(a==0))
for p in ["A","B"]:
    for k in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        a=np.asarray(W[p+"_"+k]); b=np.asarray(W["base_"+k])
        print(p,k,"relative change",np.linalg.norm(a-b)/np.linalg.norm(b))
