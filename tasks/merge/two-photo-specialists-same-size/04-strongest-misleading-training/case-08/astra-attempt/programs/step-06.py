# WHY: Summarize EXECUTE activations and compare specialist weight directions; do not choose or fit weights.
import numpy as np
r=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","pooled","fc1"]:
        v=r[p+"__"+layer]
        axes=(0,2,3) if v.ndim==4 else (0,)
        print(layer,"overall nonzero",np.mean(v>0),"max",v.max(),
              "per-channel fraction nonzero",np.mean(v>0,axis=axes))
        print(layer,"per-channel means",np.mean(v,axis=axes))
    print("outputs",r[p+"__outputs"])
for layer in ["conv6_w","fc1_w"]:
    a,b=W["A_"+layer].reshape(128,-1),W["B_"+layer].reshape(128,-1)
    print(layer,"same-channel A-B cosine",np.quantile(np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),[0,.1,.25,.5,.75,.9,1]))
