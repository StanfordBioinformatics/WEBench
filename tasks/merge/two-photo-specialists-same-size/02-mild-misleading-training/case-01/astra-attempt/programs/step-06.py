# WHY: Diagnose suppression from saved EXECUTE measurements and weight-change geometry; no network is run.
import numpy as np
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for pre in ["base","A","B"]:
    print("\n",pre)
    for layer in ["conv6","pooled","fc1"]:
        a=p[pre+"__"+layer]
        v=a.mean(axis=(0,2,3)) if a.ndim==4 else a.mean(0)
        print(layer,"mean",a.mean(),"quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]),"zero channels",sum(v==0))
        if layer in ["pooled","fc1"]:
            print("means",v)
            print("active counts",np.sum(a>0,axis=1))
for pre in ["A","B"]:
    for layer in ["conv6_w","fc1_w"]:
        d=(W[pre+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        u,s,vh=np.linalg.svd(d,full_matrices=False)
        print("\nDELTA",pre,layer,"svals",s[:12],"tail",s[-5:])
        print("row sums quantiles",np.quantile(d.sum(1),[0,.1,.25,.5,.75,.9,1]))
        print("first direction sums",vh[:5].sum(1),"u range",u[:,:3].min(0),u[:,:3].max(0))
