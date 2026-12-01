# WHY: Compute validation metrics from EXECUTE outputs and verify submission identity and tensor constraints.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
report={}
for j,p in enumerate(("A","B")):
    y=np.concatenate([q[p+"__outputs"] for q in P])
    yh=np.concatenate([q["linear15__outputs"][:,:,4*j:4*j+4] for q in P])
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((b-a)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(ratio+1.96*se)
        report[name+"_"+p]=[float(np.sqrt(ratio)),float(upper)]
        print(name+"_"+p, "NRMSE",np.sqrt(ratio),"95% upper",upper)
A=np.load("/work/answer.npz"); C=np.load("/work/linear15.npz")
assert set(A.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
for k in A.files:
    assert np.array_equal(A[k],C[k])
    assert A[k].dtype==np.float64 and np.isfinite(A[k]).all()
    assert np.max(abs(A[k]))<=1e8
    print(k,A[k].shape,A[k].dtype)
print("Total parameters:",sum(A[k].size for k in A.files))
print("Submission is identical to the validated candidate.")
import json
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":16,"passes":[1,2,3,4],"metrics":report},f,indent=2)
