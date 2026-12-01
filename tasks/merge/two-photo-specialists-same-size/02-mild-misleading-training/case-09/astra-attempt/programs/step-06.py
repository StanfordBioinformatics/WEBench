# WHY: Summarize EXECUTE measurements; this does not run or fit any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
print("keys",r.files)
for p in ["base","A","B"]:
    print("\nNETWORK",p)
    for layer in ["conv5","conv6","pooled","fc1"]:
        a=r[p+"__"+layer]
        axes=(0,2,3) if a.ndim==4 else (0,)
        print(layer, "positive fraction",np.mean(a>0),"range",a.min(),a.max(),
              "channel maxima quantiles",np.quantile(a.max(axis=axes),[0,.1,.25,.5,.75,.9,1]))
        if layer in ["conv6","fc1"]:
            print("channel means",a.mean(axis=axes))
            print("channel positive fraction",(a>0).mean(axis=axes))
    print("outputs",r[p+"__outputs"])
