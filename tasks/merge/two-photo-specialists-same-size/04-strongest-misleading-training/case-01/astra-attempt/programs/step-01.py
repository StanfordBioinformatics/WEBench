# WHY: Inspect weight magnitudes and specialist changes without running a network.
import numpy as np
print("keys", list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)),6),
          "range", (round(float(a.min()),6),round(float(a.max()),6)),
          "zeros", round(float(np.mean(a == 0)),4))
for name in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    z=np.asarray(W["base_"+name])
    for p in ["A","B"]:
        d=np.asarray(W[p+"_"+name])-z
        print("delta",p,name,"norm",np.linalg.norm(d),"relative",np.linalg.norm(d)/max(np.linalg.norm(z),1e-30))
        if d.ndim>1:
            s=np.linalg.svd(d.reshape(d.shape[0],-1),compute_uv=False)
            print("  singular values",np.round(s[:16],5),"tail",np.round(s[-8:],7))
