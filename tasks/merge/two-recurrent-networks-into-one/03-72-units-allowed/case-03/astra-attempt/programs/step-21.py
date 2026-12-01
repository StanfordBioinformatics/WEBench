# WHY: Compute validation metrics from saved EXECUTE outputs and verify candidate integrity; no network execution or fitting.
import numpy as np
import json, hashlib
paths=[f"/work/pass_{i}.npz" for i in range(1,14)]
data={key:np.concatenate([np.load(path)[key] for path in paths],axis=0)
      for key in ["A__outputs","B__outputs","answer__outputs"]}
metrics={}
for j,p in enumerate(["A","B"]):
    for prefix,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=data[p+"__outputs"][:,sl,:]
        yh=data["answer__outputs"][:,sl,j*4:j*4+4]
        mean=y.mean(axis=(0,1),keepdims=True)
        num=((yh-y)**2).sum(axis=(1,2))
        den=((y-mean)**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        value=float(np.sqrt(ratio))
        upper=float(np.sqrt(max(0,ratio+1.96*se)))
        metrics[prefix+"_"+p]={"estimate":value,"upper_95":upper}
        print(prefix+"_"+p,"estimate",format(value,".9f"),"95% upper",format(upper,".9f"))
print("Sequences:",len(data["A__outputs"]))
print("All outputs finite:",all(np.isfinite(a).all() for a in data.values()))
a=np.load("/work/answer.npz"); b=np.load("/work/shared_linear_candidate.npz")
print("Weights unchanged:",all(np.array_equal(a[k],b[k]) for k in a.files))
print("Tensor shapes/dtypes:",{k:(a[k].shape,str(a[k].dtype)) for k in a.files})
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":list(range(1,14)),"sequences":64,"metrics":metrics},f,indent=2)
