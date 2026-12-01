# WHY: Summarize saved validation outputs with the specified delta-method intervals and inspect submission constraints.
import numpy as np
import json
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
pred=np.concatenate([p["answer__outputs"] for p in runs],axis=0)
report={}
for j,s in enumerate(["A","B"]):
    truth=np.concatenate([p[s+"__outputs"] for p in runs],axis=0)
    assert np.all(np.isfinite(truth))
    for label,start in [("E",0),("F",192)]:
        y=truth[:,start:]
        yh=pred[:,start:,4*j:4*j+4]
        center=y.mean(axis=(0,1),keepdims=True)
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-center)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        report[f"{label}_{s}"]={"estimate":float(np.sqrt(ratio)),
                               "upper95":float(upper)}
print("Validation sequences:",len(pred),"length:",pred.shape[1])
print(json.dumps(report,indent=2))
assert np.all(np.isfinite(pred))
net=np.load("/work/answer.npz")
print("Arrays:",[(k,net[k].shape,str(net[k].dtype)) for k in net.files])
print("Total parameters:",sum(net[k].size for k in net.files))
print("Maximum absolute entry:",max(np.max(np.abs(net[k])) for k in net.files))
assert all(np.all(np.isfinite(net[k])) and np.max(np.abs(net[k]))<=1e8 for k in net.files)
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":len(pred),"passes":[1,2,3,4],"metrics":report},f,indent=2)
