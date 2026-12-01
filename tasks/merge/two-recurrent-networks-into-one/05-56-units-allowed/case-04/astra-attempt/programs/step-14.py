# WHY: Measure all four validation gates from EXECUTE results, without fitting or changing weights.
import numpy as np
import json
import hashlib
yh=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (6,7)])
report={}
for p,sl in (("A",slice(0,4)),("B",slice(4,8))):
    y=np.concatenate([np.load(f"/work/pass_{i}.npz")[p+"__outputs"] for i in (2,3,4,5)])
    for name,t in (("E",slice(None)),("F",slice(192,None))):
        ref=y[:,t]; pred=yh[:,t,sl]
        mean=ref.mean(axis=(0,1))
        num=np.sum((pred-ref)**2,axis=(1,2))
        den=np.sum((ref-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        result=dict(error=float(np.sqrt(ratio)),
                    upper95=float(np.sqrt(max(0,ratio+1.96*se))),
                    max_sequence_error=float(np.sqrt(num/den).max()))
        report[f"{name}_{p}"]=result
        print(f"{name}_{p}",result)
print("All candidate outputs finite:",bool(np.isfinite(yh).all()))
print("Answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_report.json","w") as f:
    json.dump(dict(sequences=32,passes=list(range(2,8)),metrics=report),f,indent=2)
