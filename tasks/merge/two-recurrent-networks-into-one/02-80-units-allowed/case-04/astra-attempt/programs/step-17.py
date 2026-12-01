# WHY: Summarize fixed-weight validation results and verify submission integrity; no fitting or weight modification.
import numpy as np, json, hashlib
ys={"A":[],"B":[]}; preds=[]
for i in range(1,11):
    R=np.load(f"/work/pass_{i}.npz")
    for p in ys: ys[p].append(R[p+"__outputs"])
    preds.append(R[("cubic49" if i==1 else "answer")+"__outputs"])
yh=np.concatenate(preds)
summary={}
for j,p in enumerate(("A","B")):
    y=np.concatenate(ys[p])
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        yy=y[:,sl]; pp=yh[:,sl,4*j:4*j+4]
        mean=yy.mean(axis=(0,1))
        num=np.sum((pp-yy)**2,axis=(1,2))
        den=np.sum((yy-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        key=name+"_"+p
        summary[key]={"estimate":float(np.sqrt(ratio)),"upper95":float(upper)}
        print(key,summary[key])
print("sequences",yh.shape[0],"all outputs finite",np.all(np.isfinite(yh)))
ans=np.load("/work/answer.npz"); original=np.load("/work/cubic49.npz")
assert set(ans.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(ans[k],original[k]) for k in ans.files)
for k in ans.files:
    a=ans[k]
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e8
    print(k,a.shape,a.dtype,"maxabs",np.max(np.abs(a)))
print("Unchanged since construction; parameter count",sum(ans[k].size for k in ans.files))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":list(range(1,11)),"sequences":50,"metrics":summary},f,indent=2)
