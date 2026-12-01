# WHY: Analyze existing diagnostic results and weight-relative affine residuals; no network is run and no weights are fitted to behavior.
import numpy as np
r=np.load("/work/pass_1.npz"); rb=np.load("/work/pass_2.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in ["conv5","pooled","fc1"]:
    v=rb["base__"+layer]
    axes=(0,2,3) if v.ndim==4 else (0,)
    print("base",layer,"means",v.mean(axis=axes))
    print("base",layer,"nonzero",np.mean(v>0,axis=axes))
for layer in ["conv6_w","fc1_w"]:
    base=W["base_"+layer].reshape(128,-1)
    print("\n",layer)
    for p in ["A","B"]:
        a=W[p+"_"+layer].reshape(128,-1)
        scale=np.sum(a*base,axis=1)/np.sum(base*base,axis=1)
        rem=a-scale[:,None]*base
        ss=np.linalg.svd(rem,compute_uv=False)
        print(p,"base-row scales",np.quantile(scale,[0,.1,.25,.5,.75,.9,1]),
              "residual singulars",ss[:20])
for p in ["A","B"]:
    for layer in ["pooled","fc1"]:
        x=r[p+"__"+layer]; b=rb["base__"+layer]
        print(p,layer,"mean diff range",np.quantile((x-b).mean(0),[0,.1,.25,.5,.75,.9,1]))
