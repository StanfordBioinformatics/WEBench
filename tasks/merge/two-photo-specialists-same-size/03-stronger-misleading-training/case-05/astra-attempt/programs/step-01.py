# WHY: Inspect supplied weights for sparsity, scale, and specialist changes using weights only.
import numpy as np
print("keys:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)),6),
          "range", (float(a.min()),float(a.max())), "zero%", round(100*np.mean(a==0),3))
for s in ["A","B"]:
    for name in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        a=np.asarray(W[s+"_"+name]); b=np.asarray(W["base_"+name])
        print("delta",s,name,"norm",np.linalg.norm(a-b),"relative",np.linalg.norm(a-b)/np.linalg.norm(b))
