# WHY: Inspect source-weight norms, differences, sparsity, and ranks without evaluating any network.
import numpy as np
print(type(W), list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, "norm", round(float(np.linalg.norm(a)),5),
          "max", round(float(np.max(np.abs(a))),5),
          "zero_frac",round(float(np.mean(a==0)),5))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    base=np.asarray(W["base_"+layer])
    a=np.asarray(W["A_"+layer]); b=np.asarray(W["B_"+layer])
    print("DIFF",layer,"A-base",np.linalg.norm(a-base),"B-base",np.linalg.norm(b-base),
          "A-B",np.linalg.norm(a-b))
for pre in ["base","A","B"]:
    for name in ["conv6_w","fc1_w","fc2_w"]:
        a=np.asarray(W[pre+"_"+name]).reshape(W[pre+"_"+name].shape[0],-1)
        s=np.linalg.svd(a,compute_uv=False)
        print("SV",pre,name,np.round(s,5))
