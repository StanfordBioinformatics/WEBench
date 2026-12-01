# WHY: Analyze EXECUTE outputs and compare frozen candidates; no fitting or network execution.
import numpy as np, json, shutil, hashlib
N=2.6455384546558784
res={name:[] for name in ["C","D","F"]}
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    y=z["source__outputs"]
    for name in res:
        yp=z[f"candidate_{name}__outputs"]
        res[name].append((y,yp))
metrics={}
for name,batches in res.items():
    y=np.vstack([a for a,b in batches]); yp=np.vstack([b for a,b in batches])
    sq=np.mean((yp-y)**2,axis=1)
    metrics[name]=dict(n=len(sq),relative_rms=float(np.sqrt(sq.mean())/N),
        relative_rms_upper=float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N),
        disagreements=int(np.sum(y.argmax(1)!=yp.argmax(1))),
        tail_count=int(np.sum(np.sqrt(sq)/N>0.1)),
        largest_relative_error=float(np.sqrt(sq.max())/N))
    print(name,metrics[name])
chosen=min(metrics,key=lambda name:metrics[name]["relative_rms"])
manifest=json.load(open("/work/candidates.json"))
path=manifest[chosen]["path"]
assert hashlib.sha256(open(path,"rb").read()).hexdigest()==manifest[chosen]["sha256"]
shutil.copyfile(path,"/work/answer.npz")
json.dump(dict(chosen=chosen,comparison=metrics),open("/work/selection.json","w"),indent=2)
print("Selected unchanged frozen candidate",chosen)
