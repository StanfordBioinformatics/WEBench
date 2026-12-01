# WHY: Inspect supplied weight arrays and layer-wise changes using weights only.
import numpy as np
import os
print(type(W))
print(sorted(W.keys()))
for k in sorted(W):
    a = W[k]
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "range", (float(a.min()), float(a.max())))
for layer in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
    a,b,c = W["A_"+layer],W["B_"+layer],W["base_"+layer]
    print("CHANGE",layer, "A-base",np.linalg.norm(a-c),"B-base",np.linalg.norm(b-c),
          "A-B",np.linalg.norm(a-b),
          "delta cosine", np.vdot(a-c,b-c)/(np.linalg.norm(a-c)*np.linalg.norm(b-c)))
for pre in ["base","A","B"]:
    for layer in ["conv6_w","fc1_w","fc2_w"]:
        m = W[pre+"_"+layer].reshape(W[pre+"_"+layer].shape[0],-1)
        ns=np.linalg.norm(m,axis=1)
        s=np.linalg.svd(m,compute_uv=False)
        print(pre,layer,"row norms", np.round(np.quantile(ns,[0,.1,.25,.5,.75,.9,1]),5),
              "singular",np.round(s[:12],4), "tail",np.round(s[-8:],6))
os.makedirs("/work",exist_ok=True)
