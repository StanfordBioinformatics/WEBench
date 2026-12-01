# WHY: Compute validation error ratios and sequence-level confidence intervals from EXECUTE results only.
import numpy as np, json, hashlib
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,17)]
ys={p:np.concatenate([r[p+"__outputs"] for r in runs]) for p in ["A","B"]}
yh=np.concatenate([r["answer__outputs"] for r in runs])
assert np.isfinite(yh).all() and all(np.isfinite(a).all() for a in ys.values())
results={}
for j,p in enumerate(["A","B"]):
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=ys[p][:,sl]; pred=yh[:,sl,4*j:4*j+4]
        ybar=y.mean(axis=(0,1))
        num=np.sum((pred-y)**2,axis=(1,2))
        den=np.sum((y-ybar)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        lo=np.sqrt(max(0.,ratio-1.959963984540054*se))
        hi=np.sqrt(ratio+1.959963984540054*se)
        key=name+"_"+p
        results[key]={"estimate":float(np.sqrt(ratio)),"lower95":float(lo),"upper95":float(hi)}
        print(key,"estimate %.8f, 95%% interval [%.8f, %.8f]"%(np.sqrt(ratio),lo,hi))
        print("  per-sequence NRMSE quantiles:",np.quantile(np.sqrt(num/den),[0,.5,.9,.99,1]))
record=json.load(open("/work/design_record.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==record["sha256"]
print("Frozen file unchanged; 80 independent sequences; all outputs finite.")
with open("/work/validation_summary.json","w") as f:
    json.dump({"passes":list(range(1,17)),"sequences":80,"metrics":results,"sha256":digest},f,indent=2)
