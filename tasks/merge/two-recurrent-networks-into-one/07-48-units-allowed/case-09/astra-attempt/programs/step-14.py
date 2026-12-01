# WHY: Summarize validation outputs and confirm the submitted tensors still match the original weight-only construction.
import numpy as np, json, hashlib
results=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
yh=np.concatenate([r["answer__outputs"] for r in results])
summary={}
for j,p in enumerate(("A","B")):
    y=np.concatenate([r[p+"__outputs"] for r in results])
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; ah=yh[:,sl,4*j:4*j+4]
        num=np.sum((a-ah)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        key=name+"_"+p
        summary[key]={"error":float(np.sqrt(ratio)), "95_percent_upper":float(upper)}
        print(key,summary[key],"max per-sequence error",float(np.sqrt(num/den).max()))
q=np.load("/work/answer.npz"); orig=np.load("/work/shared16.npz")
print("Unchanged:",all(np.array_equal(q[k],orig[k]) for k in q.files))
print("All validation outputs finite:",bool(np.isfinite(yh).all()))
print("Schema:",[(k,q[k].shape,str(q[k].dtype)) for k in q.files])
print("Parameter count:",sum(q[k].size for k in q.files))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f:
    json.dump(summary,f,indent=2)
