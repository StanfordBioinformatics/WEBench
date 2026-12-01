# WHY: Measure the fixed submission's four grading metrics from EXECUTE outputs, without changing weights.
import numpy as np
import json
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz")
later=[np.load(f"/work/pass_{i}.npz") for i in range(3,8)]
def metrics(y,yh):
    den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
    num=np.sum((yh-y)**2,axis=(1,2))
    ratio=num.mean()/den.mean()
    se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
    return {"error":float(np.sqrt(ratio)),
            "upper95":float(np.sqrt(max(0,ratio+1.96*se))),
            "max_abs_error":float(np.max(np.abs(yh-y)))}
report={}
for group,include_first in (("independent_25",False),("pooled_30",True)):
    report[group]={}
    for source,offset in (("A",0),("B",4)):
        ys=[p[source+"__outputs"] for p in later]
        preds=[p["answer__outputs"][:,:,offset:offset+4] for p in later]
        if include_first:
            ys=[p1[source+"__outputs"]]+ys
            preds=[p2["filter_split42__outputs"][:,:,offset:offset+4]]+preds
        y=np.concatenate(ys); yh=np.concatenate(preds)
        assert np.all(np.isfinite(yh))
        report[group]["E_"+source]=metrics(y,yh)
        report[group]["F_"+source]=metrics(y[:,192:],yh[:,192:])
print(json.dumps(report,indent=2))
with open("/work/validation_report.json","w") as f:
    json.dump(report,f,indent=2)
a=np.load("/work/answer.npz")
print("Parameter count:",sum(v.size for v in a.values()))
print("Largest parameter:",max(float(np.max(np.abs(v))) for v in a.values()))
print("All float64 and finite:",all(v.dtype==np.float64 and np.all(np.isfinite(v)) for v in a.values()))
