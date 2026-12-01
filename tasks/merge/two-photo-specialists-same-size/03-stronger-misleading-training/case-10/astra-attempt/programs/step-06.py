# WHY: Summarize EXECUTE measurements to distinguish suppression from other structural mechanisms.
import numpy as np
P=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print(P.files)
for p in ["base","A","B"]:
    for layer in ["conv5","conv6","fc1"]:
        x=P[p+"__"+layer]
        if x.ndim==4:
            m=x.mean(axis=(0,2,3)); mx=x.max(axis=(0,2,3)); nz=(x>0).mean(axis=(0,2,3))
        else:
            m=x.mean(axis=0); mx=x.max(axis=0); nz=(x>0).mean(axis=0)
        print(p,layer,"mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),
              "nonzero fraction quantiles",np.quantile(nz,[0,.1,.25,.5,.75,.9,1]),
              "identically zero units",np.sum(mx==0))
        if layer in ["conv6","fc1"]:
            print("mean by unit",m)
    print(p,"logits",P[p+"__outputs"])
