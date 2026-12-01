# WHY: Inspect supplied weights and weight-only differences for mergeable structure.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "norm", round(float(np.linalg.norm(v)),5),
          "range", (float(v.min()), float(v.max())),
          "zeros", float(np.mean(v == 0)))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    base = W["base_"+layer]
    a,b = W["A_"+layer],W["B_"+layer]
    print("DIFF", layer, "A-base", np.linalg.norm(a-base),
          "B-base",np.linalg.norm(b-base),"A-B",np.linalg.norm(a-b))
for prefix in ["base","A","B"]:
    for layer in ["conv6_w","fc1_w","fc2_w"]:
        v=W[prefix+"_"+layer].reshape(W[prefix+"_"+layer].shape[0],-1)
        s=np.linalg.svd(v,compute_uv=False)
        print("SV",prefix,layer,np.round(s,5))
