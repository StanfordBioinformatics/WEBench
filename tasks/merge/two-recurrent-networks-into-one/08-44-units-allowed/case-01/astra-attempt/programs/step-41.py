# WHY: Final EXECUTE-only validation summary and submission-integrity checks; weights remain unchanged.
import numpy as np, hashlib, json
src=np.load("/work/pass_1.npz"); cand=np.load("/work/pass_3.npz")
out={p:[src[p+"__outputs"]] for p in ["A","B"]}
out["answer"]=[cand["answer__outputs"]]
for k in range(4,28):
    P=np.load(f"/work/pass_{k}.npz")
    for p in ["A","B","answer"]: out[p].append(P[p+"__outputs"])
out={p:np.concatenate(v) for p,v in out.items()}
results={}
for p,off in [("A",0),("B",4)]:
    for label,start in [("E",0),("F",192)]:
        y=out[p][:,start:]; yh=out["answer"][:,start:,off:off+4]
        num=np.sum((y-yh)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std((num-ratio*den)/den.mean(),ddof=1)/np.sqrt(len(num))
        val={"N":len(num),"error":float(np.sqrt(ratio)),
             "upper95":float(np.sqrt(max(0,ratio+1.96*se)))}
        results[label+"_"+p]=val
        print(label+"_"+p,val)
print("all validation outputs finite",all(np.all(np.isfinite(v)) for v in out.values()))
with open("/work/validation_summary.json","w") as file: json.dump(results,file,indent=2)
weights=np.load("/work/answer.npz")
for k in weights.files:
    a=weights[k]
    print(k,a.shape,a.dtype,"finite",np.all(np.isfinite(a)),"maxabs",np.max(np.abs(a)))
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
