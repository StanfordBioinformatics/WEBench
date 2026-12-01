# WHY: Summarize EXECUTE measurements with the specified delta-method intervals and verify the unchanged submission tensors.
import numpy as np
import json
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
results={}
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    y=np.concatenate([r[p+"__outputs"] for r in runs],axis=0)
    yh=np.concatenate([r["linear_merge__outputs"][:,:,sl] for r in runs],axis=0)
    for metric,t in [("E",slice(None)),("F",slice(192,256))]:
        a=y[:,t]; b=yh[:,t]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        vals=dict(estimate=float(np.sqrt(ratio)),
                  upper95=float(np.sqrt(ratio+1.96*se)),
                  max_absolute_error=float(np.max(np.abs(a-b))))
        results[f"{metric}_{p}"]=vals
        print(metric,p,vals)
A=np.load("/work/answer.npz"); B=np.load("/work/linear_merge.npz")
expected={"W_ih":(240,8),"W_hh":(240,80),"b_ih":(240,),
          "b_hh":(240,),"V":(8,80),"c":(8,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    assert A[name].shape==shape and A[name].dtype==np.float64
    assert np.array_equal(A[name],B[name])
    assert np.all(np.isfinite(A[name])) and np.max(np.abs(A[name]))<=1e8
print("Submission is identical to tested candidate; schema, float64, and numerical limits verified.")
print("Parameter count",sum(A[k].size for k in A.files))
with open("/work/validation.json","w") as f:
    json.dump({"passes":list(range(1,9)),"sequences":32,"metrics":results},f,indent=2)
