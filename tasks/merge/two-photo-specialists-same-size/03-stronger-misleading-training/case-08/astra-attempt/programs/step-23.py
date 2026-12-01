# WHY: Analyze measured preactivations from the offset diagnostic; no network computations or fitting.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_5.npz")
for p in ["A","B"]:
    key=p+"_conv6_offset"
    f=r[key+"__conv6"]
    print("\n",p,"minimum offset activation",f.min())
    assert f.min()>0
    z=f-100.
    mean=z.mean((0,2,3))
    std=z.std((0,2,3))
    mn=z.min((0,2,3));mx=z.max((0,2,3))
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    dn=np.linalg.norm(d,axis=1)
    print("[ID, preactivation mean, sd, min, max, incoming update norm]")
    print(np.c_[np.arange(128),mean,std,mn,mx,dn])
    # Summary of correlations only; no regression or parameter selection.
    pooled=z.mean((2,3))
    corr=np.corrcoef(pooled.T)
    np.fill_diagonal(corr,-1)
    print("nearest pooled preactivation correlation q",np.quantile(corr.max(1),[0,.1,.5,.9,1]))
    g5=r[key+"__conv5"]
    print("conv5 mean per-image",g5.mean((1,2,3)))
