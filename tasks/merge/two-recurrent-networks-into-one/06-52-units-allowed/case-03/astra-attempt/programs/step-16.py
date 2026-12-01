# WHY: Compute validation statistics from EXECUTE outputs and verify the final weight file; no fitting.
import numpy as np
from scipy.stats import norm
parts=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
pred=np.concatenate([e[("baseline" if i==0 else "answer")+"__outputs"] for i,e in enumerate(parts)])
report={}
for j,p in enumerate(["A","B"]):
    target=np.concatenate([e[p+"__outputs"] for e in parts])
    for name,sl in [(f"E_{p}",slice(None)),(f"F_{p}",slice(192,256))]:
        y=target[:,sl]; yh=pred[:,sl,4*j:4*j+4]
        mean=y.mean(axis=(0,1))
        a=np.sum((yh-y)**2,axis=(1,2))
        b=np.sum((y-mean)**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/(np.sqrt(len(a))*b.mean())
        upper=np.sqrt(max(0,ratio+norm.ppf(.975)*se))
        value=np.sqrt(ratio)
        report[name]=np.array([value,upper])
        print(name,"NRMSE",value,"95% upper",upper,
              "worst sequence NRMSE",np.sqrt(np.max(a/b)))
base=np.load("/work/baseline.npz"); answer=np.load("/work/answer.npz")
assert set(answer.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in answer.files:
    assert np.array_equal(answer[k],base[k])
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all() and np.max(np.abs(answer[k]))<=1e8
print("Unchanged candidate; finite float64 tensors; validation sequences:",len(pred))
np.savez("/work/validation_summary.npz",**report)
