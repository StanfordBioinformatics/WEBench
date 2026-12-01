# WHY: Summarize validation of the fixed analytic candidate and inspect submission integrity; no weights are changed.
import numpy as np
import json
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
pred=np.concatenate([r["answer__outputs"] for r in runs])
report={}
for j,p in enumerate(["A","B"]):
    y=np.concatenate([r[p+"__outputs"] for r in runs])
    yh=pred[:,:,4*j:4*j+4]
    assert np.all(np.isfinite(yh))
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        yy=y[:,sl]; pp=yh[:,sl]
        num=np.sum((pp-yy)**2,axis=(1,2))
        den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        value=float(np.sqrt(ratio))
        upper=float(np.sqrt(ratio+1.96*se))
        key=f"{name}_{p}"
        report[key]={"estimate":value,"upper_95":upper}
        print(key,"estimate",value,"upper_95",upper)
    print(p,"maximum absolute error",float(np.max(np.abs(yh-y))))
report["sequences"]=len(pred)
with open("/work/validation_report.json","w") as f:
    json.dump(report,f,indent=2)
a=np.load("/work/answer.npz")
for k in a.files:
    assert a[k].dtype == np.float64
    assert np.isfinite(a[k]).all()
    assert np.max(np.abs(a[k]))<=1e8
    print(k,a[k].shape)
print("Validation sequences:",len(pred),"; weights unchanged.")
