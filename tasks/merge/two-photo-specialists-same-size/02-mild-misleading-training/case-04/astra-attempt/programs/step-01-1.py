# WHY: Inspect supplied weights, update sizes, and singular spectra to identify mergeable structure.
import numpy as np
print(type(W), sorted(W.keys()))
for k in sorted(W):
    x=np.asarray(W[k])
    print(k, x.shape, "norm", round(float(np.linalg.norm(x)),5),
          "range", (round(float(x.min()),5),round(float(x.max()),5)))
for p in ["A","B"]:
    for s in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        a=np.asarray(W[p+"_"+s]); b=np.asarray(W["base_"+s])
        d=a-b
        print(p,s,"delta",np.linalg.norm(d),"relative",np.linalg.norm(d)/np.linalg.norm(b))
        if s.endswith("_w"):
            sv=np.linalg.svd(d.reshape(d.shape[0],-1),compute_uv=False)
            print("delta singular:",np.round(sv,5))
print("work directory:")
import os
print(os.listdir("/work"))
