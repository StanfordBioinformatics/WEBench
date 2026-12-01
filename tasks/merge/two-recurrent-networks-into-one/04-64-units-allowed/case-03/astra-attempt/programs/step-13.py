# WHY: Evaluate the unchanged submission using only saved EXECUTE outputs and the stated delta-method confidence rule.
import numpy as np
import json, hashlib
pred=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [6,7]],axis=0)
report={}
for p,offset in [("A",0),("B",4)]:
    truth=np.concatenate([np.load(f"/work/pass_{i}.npz")[p+"__outputs"] for i in [2,3,4,5]],axis=0)
    for label,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=truth[:,sl,:]
        yh=pred[:,sl,offset:offset+4]
        mean=y.mean(axis=(0,1),keepdims=True)
        numerator=np.sum((yh-y)**2,axis=(1,2))
        denominator=np.sum((y-mean)**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        influence=(numerator-ratio*denominator)/denominator.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(y))
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        result={"error":float(np.sqrt(ratio)),"upper95":float(upper),"sequences":len(y)}
        report[label+"_"+p]=result
        print(label+"_"+p,result)
a=np.load("/work/answer.npz")
b=np.load("/work/linear_shared.npz")
assert all(np.array_equal(a[k],b[k]) for k in a.files)
assert np.isfinite(pred).all()
assert all(a[k].dtype == np.float64 and np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e8 for k in a.files)
print("Submission unchanged; outputs and weights finite.")
print("Parameter count:",sum(a[k].size for k in a.files))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f:
    json.dump(report,f,indent=2)
