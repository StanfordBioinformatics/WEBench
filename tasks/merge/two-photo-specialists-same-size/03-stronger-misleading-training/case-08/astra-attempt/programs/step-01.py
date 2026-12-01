# WHY: Inspect the supplied weights for sparsity, rank, and changes from BASE.
import numpy as np
print("keys", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", round(float(np.linalg.norm(a)),5),
          "range", (round(float(a.min()),5),round(float(a.max()),5)),
          "zero%", round(float(np.mean(a==0))*100,3))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    base=np.asarray(W["base_"+layer])
    for p in ["A","B"]:
        a=np.asarray(W[p+"_"+layer])
        print("delta",p,layer, np.linalg.norm(a-base), "cos",
              np.vdot(a,base)/(np.linalg.norm(a)*np.linalg.norm(base)))
