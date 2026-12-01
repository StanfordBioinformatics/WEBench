# WHY: Diagnose the fixed weight-derived masks against existing EXECUTE results; no weights are fitted or selected here.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
m=np.load("/work/provisional_masks.npz"); r=np.load("/work/pass_1.npz")
for s in ["A","B"]:
    print("\n",s)
    for layer,arr in [("conv6",r[s+"__conv6"]),("fc1",r[s+"__fc1"])]:
        for role in ["linear","dead","nonlinear"]:
            ids=m[s+"_"+layer+"_"+role]
            a=arr[:,ids]
            print(layer,role,"size",len(ids),"per-image mean",a.mean(tuple(range(1,a.ndim))),
                  "per-image zero fraction",(a==0).mean(tuple(range(1,a.ndim))))
            if role=="linear":
                z=np.moveaxis(a,1,-1).reshape(-1,len(ids))
                sv=np.linalg.svd(z-z.mean(0),compute_uv=False)
                print("diagnostic activation variance fractions first 12",np.cumsum(sv[:12]**2)/np.sum(sv**2))
