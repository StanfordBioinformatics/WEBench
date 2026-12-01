# WHY: Aggregate EXECUTE-only validation errors and verify file identity; no weight fitting or network execution.
import numpy as np
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
metrics={}
for p,sl in (("A",slice(0,4)),("B",slice(4,8))):
    y=np.concatenate([r[p+"__outputs"] for r in runs])
    yh=np.concatenate([r["linear_merge__outputs"][:,:,sl] for r in runs])
    for label,steps in (("E",slice(None)),("F",slice(192,256))):
        a=y[:,steps]; d=yh[:,steps]-a
        num=np.sum(d*d,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std((num-ratio*den)/den.mean(),ddof=1)/np.sqrt(len(num))
        upper=np.sqrt(max(0,ratio+1.96*se))
        metrics[label+"_"+p]=(float(np.sqrt(ratio)),float(upper))
        print(label+"_"+p,"NRMSE",np.sqrt(ratio),"95% upper",upper)
a=np.load("/work/answer.npz")
b=np.load("/work/linear_merge.npz")
assert set(a.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in a.files:
    assert np.array_equal(a[k],b[k])
    assert a[k].dtype==np.float64
    assert np.all(np.isfinite(a[k])) and np.max(abs(a[k]))<=1e8
print("Submission is identical to tested candidate; all arrays finite float64 and within parameter limits.")
print("Validation sequences:",len(y))
