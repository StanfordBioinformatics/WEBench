# WHY: Report validation metrics for fixed weights using EXECUTE outputs only,
# and inspect the submission's shape, dtype, and finiteness.
import numpy as np
runs=[np.load(f"/work/pass_{j}.npz") for j in range(1,5)]
for ip,name in enumerate(["A","B"]):
    y=np.concatenate([r[name+"__outputs"] for r in runs])
    yh=np.concatenate([r["answer__outputs"][:,:,ip*4:(ip+1)*4] for r in runs])
    for label,sl in [("E_"+name,slice(None)),("F_"+name,slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(label,"estimate",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)))
a=np.load("/work/answer.npz")
print("Parameters:",sum(v.size for v in a.values()))
for k in a.files:
    v=a[k]
    print(k,v.shape,v.dtype,"finite",np.all(np.isfinite(v)),"maxabs",np.max(abs(v)))
