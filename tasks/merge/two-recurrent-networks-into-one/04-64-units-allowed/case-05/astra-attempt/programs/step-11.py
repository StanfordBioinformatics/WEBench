# WHY: Summarize independent EXECUTE validation and inspect submission format;
# no weights are selected, fitted, or modified from these results.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,6)]
pred=np.concatenate([p["answer__outputs"] for p in runs],axis=0)
report={}
print("Validation sequences:",len(pred))
for j,p in enumerate(["A","B"]):
    ref=np.concatenate([q[p+"__outputs"] for q in runs],axis=0)
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=ref[:,sl];yh=pred[:,sl,4*j:4*j+4]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        influence=(num-ratio*den)/den.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(num))
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(f"{name}_{p}: estimate={np.sqrt(ratio):.9f}, 95% upper={upper:.9f}")
        report[name+"_"+p]=np.array([np.sqrt(ratio),upper])
np.savez("/work/validation_summary.npz",**report)
C=np.load("/work/answer.npz")
for k in C.files:
    a=C[k]
    print(k,a.shape,a.dtype,"finite",np.isfinite(a).all(),"max_abs",np.max(np.abs(a)))
assert set(C.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(C[k].dtype==np.float64 and np.isfinite(C[k]).all()
           and np.max(np.abs(C[k]))<=1e8 for k in C.files)
