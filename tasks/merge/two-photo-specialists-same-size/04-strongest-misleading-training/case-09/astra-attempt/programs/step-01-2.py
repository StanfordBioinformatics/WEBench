# WHY: Inspect weight statistics, changes from BASE, and matrix spectra for algebraic merge opportunities.
import numpy as np
print("Arrays:", list(W.keys()))
for prefix in ["base", "A", "B"]:
    for name in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
        a=np.asarray(W[prefix+"_"+name])
        print(prefix, name, a.shape, "norm",np.linalg.norm(a),"range",(a.min(),a.max()),
              "zero_frac",np.mean(a==0))
        if name.endswith("_w"):
            m=a.reshape(a.shape[0],-1)
            s=np.linalg.svd(m,compute_uv=False)
            print("  singular values:",np.round(s[::8],5), "last",np.round(s[-8:],7))
for name in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    a,b,c=[np.asarray(W[p+"_"+name]) for p in ["A","B","base"]]
    print("differences",name,"A-base",np.linalg.norm(a-c),"B-base",np.linalg.norm(b-c),"A-B",np.linalg.norm(a-b))
