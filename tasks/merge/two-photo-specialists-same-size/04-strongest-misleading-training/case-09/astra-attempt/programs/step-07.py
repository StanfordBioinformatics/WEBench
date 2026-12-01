# WHY: Summarize EXECUTE diagnostics to distinguish sparsity, stable signs, and shared activity patterns.
import numpy as np
r=np.load("/work/pass_1.npz")
print("keys",r.files)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for p in ["base","A","B"]:
    print("\n",p)
    f=r[p+"__conv6"]; g=r[p+"__pooled"]; h=r[p+"__fc1"]
    z=(f==0).mean(axis=(0,2,3)); m=f.mean(axis=(0,2,3))
    print("conv6 overall zero fraction",np.mean(f==0))
    print("conv6 zero fraction",z)
    print("conv6 mean",m)
    print("conv6 min/max across sample and space",np.quantile(f.min(axis=(0,2,3)),[0,.25,.5,.75,1]),np.quantile(f.max(axis=(0,2,3)),[0,.25,.5,.75,1]))
    print("fc1 zero fraction",np.mean(h==0,axis=0))
    print("fc1 mean",h.mean(0))
    print("outputs",r[p+"__outputs"])
c=r["base__conv5"]
print("conv5 mean quantiles",np.quantile(c.mean(axis=(0,2,3)),[0,.1,.5,.9,1]))
print("conv5 global range",c.min(),c.max())
