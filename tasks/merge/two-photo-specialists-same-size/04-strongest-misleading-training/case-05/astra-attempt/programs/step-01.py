# WHY: Inspect supplied weight norms, differences, and spectra without running any network.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, "norm", np.linalg.norm(x), "range", (x.min(), x.max()))
for layer in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
    a,b,c = [np.asarray(W[p+"_"+layer]) for p in ["A","B","base"]]
    print("DIFF", layer, "A-base", np.linalg.norm(a-c), "B-base", np.linalg.norm(b-c),
          "A-B",np.linalg.norm(a-b))
for p in ["base","A","B"]:
    for layer in ["conv6_w","fc1_w","fc2_w"]:
        x=np.asarray(W[p+"_"+layer]).reshape(W[p+"_"+layer].shape[0],-1)
        s=np.linalg.svd(x,compute_uv=False)
        print("SPECTRUM",p,layer,np.round(s,5))
