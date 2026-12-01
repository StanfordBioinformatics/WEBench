# WHY: Compute the stated validation metrics from EXECUTE outputs, without modifying weights.
import numpy as np
D={i:np.load(f"/work/pass_{i}.npz") for i in range(1,8)}
yh=np.concatenate([D[1]["linear_shared__outputs"],D[4]["answer__outputs"],D[7]["answer__outputs"]])
report={}
for p,off,passes in [("A",0,[1,2,5]),("B",4,[1,3,6])]:
    y=np.concatenate([D[i][p+"__outputs"] for i in passes])
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl,off:off+4]
        numerator=np.sum((a-b)**2,axis=(1,2))
        denominator=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/(np.sqrt(len(y))*denominator.mean())
        upper=np.sqrt(ratio+1.96*se)
        report[label+"_"+p]=[float(np.sqrt(ratio)),float(upper)]
        print(label+"_"+p,"point",np.sqrt(ratio),"95% upper",upper,
              "worst single-sequence normalized error",np.sqrt(np.max(numerator/denominator)))
print("independent sequences",len(yh),"sequence length",yh.shape[1])
N=np.load("/work/answer.npz")
print("parameter count",sum(a.size for a in N.values()))
print("all float64",all(a.dtype==np.float64 for a in N.values()))
print("all finite",all(np.isfinite(a).all() for a in N.values()))
print("max absolute parameter",max(np.max(abs(a)) for a in N.values()))
import json
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":len(yh),"metrics":report,"execute_passes":list(range(1,8))},f,indent=2)
