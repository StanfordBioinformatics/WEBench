# WHY: Measure aggregate validation errors and confidence bounds from saved EXECUTE outputs only.
import numpy as np
import json
Y={"A":[],"B":[]}; Yhat=[]
for k in range(1,14):
    D=np.load(f"/work/pass_{k}.npz")
    for p in ("A","B"):
        Y[p].append(D[p+"__outputs"])
    Yhat.append(D[("shared_linear" if k==1 else "answer")+"__outputs"])
Y={p:np.concatenate(v) for p,v in Y.items()}
Yhat=np.concatenate(Yhat)
metrics={}
print("Independent validation sequences:",len(Yhat))
print("All outputs finite:",np.isfinite(Yhat).all())
for j,p in enumerate(("A","B")):
    for label,sl in (("E",slice(None)),("F",slice(192,None))):
        y=Y[p][:,sl]
        yh=Yhat[:,sl,4*j:4*j+4]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        lo=np.sqrt(max(0,ratio-1.96*se))
        hi=np.sqrt(max(0,ratio+1.96*se))
        key=label+"_"+p
        metrics[key]={"error":float(np.sqrt(ratio)), "lower95":float(lo),"upper95":float(hi)}
        print(key,metrics[key],"max absolute output error",float(np.max(np.abs(yh-y))))
with open("/work/validation_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)
D=np.load("/work/answer.npz")
assert D.files==["W_ih","W_hh","b_ih","b_hh","V","c"]
print("Parameter count",sum(D[k].size for k in D.files))
print("Submission identical to frozen shared design:",
      all(np.array_equal(D[k],np.load("/work/shared_linear.npz")[k]) for k in D.files))
