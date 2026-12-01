# WHY: Measure errors and sequence-level confidence bounds from EXECUTE results
# for the unchanged candidate. This performs validation only, not fitting.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
pred=np.concatenate([p[("shared_linear" if i==0 else "answer")+"__outputs"]
                     for i,p in enumerate(P)])
report={}
for j,name in enumerate(["A","B"]):
    target=np.concatenate([p[name+"__outputs"] for p in P])
    for metric,sl in [("E",slice(None)),("F",slice(192,None))]:
        y=target[:,sl]; yh=pred[:,sl,4*j:4*j+4]
        a=np.sum((yh-y)**2,axis=(1,2))
        b=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/(np.sqrt(len(a))*b.mean())
        upper=np.sqrt(ratio+1.96*se)
        key=metric+"_"+name
        report[key]=[float(np.sqrt(ratio)),float(upper)]
        print(key,"estimate",report[key][0],"95% upper",upper,
              "max per-sequence ratio sqrt",np.max(np.sqrt(a/b)))
print("Sequences",len(pred),"all predictions finite",np.isfinite(pred).all())
import json
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":[1,2,3,4],"sequences":len(pred),"metrics":report},f,indent=2)
