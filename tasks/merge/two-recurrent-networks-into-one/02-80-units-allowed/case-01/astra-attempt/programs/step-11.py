# WHY: Aggregate validation errors and delta-method intervals, and verify the unchanged analytic candidate's tensor limits.
import numpy as np
sources={p:[] for p in ["A","B"]}
pred=[]
for k in range(1,5):
    P=np.load(f"/work/pass_{k}.npz")
    for p in sources:
        sources[p].append(P[p+"__outputs"])
    pred.append(P[("preserve_A" if k==1 else "answer")+"__outputs"])
yh=np.concatenate(pred)
report={}
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    y=np.concatenate(sources[p])
    for label,ts in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,ts]; b=yh[:,ts,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[p+"_"+label]=(float(np.sqrt(ratio)),float(upper))
        print(p,label,"NRMSE",np.sqrt(ratio),"95% upper",upper)
F=np.load("/work/answer.npz"); G=np.load("/work/preserve_A.npz")
print("Identical to pre-validation preserve_A:",all(np.array_equal(F[k],G[k]) for k in F.files))
print("All weights finite:",all(np.isfinite(F[k]).all() for k in F.files))
print("Max absolute weight:",max(np.max(np.abs(F[k])) for k in F.files))
print("Parameter count:",sum(F[k].size for k in F.files))
print("All observed outputs finite:",np.isfinite(yh).all())
import json
with open("/work/validation_report.json","w") as f:
    json.dump({"sequences":len(yh),"metrics":report,"passes":[1,2,3,4]},f,indent=2)
