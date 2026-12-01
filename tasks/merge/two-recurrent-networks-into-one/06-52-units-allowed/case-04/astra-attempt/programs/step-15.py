# WHY: Aggregate measured outputs from EXECUTE and verify the fixed candidate; no fitting or network execution.
import numpy as np
files=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
ys={p:np.concatenate([f[p+"__outputs"] for f in files]) for p in ["A","B"]}
yh=np.concatenate([f[("shared15" if i==0 else "answer")+"__outputs"] for i,f in enumerate(files)])
print("validation sequences",yh.shape[0],"all outputs finite",np.isfinite(yh).all())
for j,p in enumerate(["A","B"]):
    for label,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=ys[p][:,sl]
        pred=yh[:,sl,4*j:4*j+4]
        num=np.sum((pred-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        q=num.mean()/den.mean()
        se=np.std(num-q*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        print(f"{label}_{p}: estimate={np.sqrt(q):.9f}, 95%-upper={np.sqrt(q+1.96*se):.9f}, "
              f"largest per-sequence ratio={np.sqrt(np.max(num/den)):.9f}")
a=np.load("/work/answer.npz"); base=np.load("/work/shared15.npz")
print("identical to pre-validation candidate",all(np.array_equal(a[k],base[k]) for k in a.files))
print("schema",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("finite",all(np.isfinite(a[k]).all() for k in a.files),"maxabs",max(np.max(np.abs(a[k])) for k in a.files))
