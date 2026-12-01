# WHY: Compute validation errors and their sequence-level confidence upper bounds from EXECUTE results only; leave the submitted weights unchanged.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
yh=np.concatenate([r["answer__outputs"] for r in runs],axis=0)
print("Validation sequences:",len(yh))
for j,p in enumerate(["A","B"]):
    y=np.concatenate([r[p+"__outputs"] for r in runs],axis=0)
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        yy=y[:,sl]
        pred=yh[:,sl,4*j:4*j+4]
        mean=yy.mean(axis=(0,1))
        num=np.sum((pred-yy)**2,axis=(1,2))
        den=np.sum((yy-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(ratio+1.96*se)
        print(f"{name}_{p}: estimate={np.sqrt(ratio):.9f}, 95% upper={upper:.9f}")
print("All measured outputs finite:",bool(np.isfinite(yh).all()))
a=np.load("/work/answer.npz")
print("Submission tensors:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Parameter count:",sum(a[k].size for k in a.files))
