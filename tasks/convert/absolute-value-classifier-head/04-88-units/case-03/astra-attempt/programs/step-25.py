# WHY: Compare recorded outputs of two prebuilt candidates, without changing their weights.
import numpy as np, json, shutil, hashlib
N=2.6455384546558784
ys=[]; cs=[]; ds=[]
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    ys.append(z["source__outputs"]); cs.append(z["candidate_C__outputs"]); ds.append(z["candidate_D__outputs"])
for j in range(4):
    for p in [5+2*j,6+2*j]:
        z=np.load(f"/work/pass_{p}.npz")
        ys.append(z["source__outputs"]); cs.append(z["answer__outputs"])
    ds.append(np.load(f"/work/pass_{13+j}.npz")["candidate_D__outputs"])
y=np.vstack(ys); c=np.vstack(cs); d=np.vstack(ds)
metrics={}
for name,pred in [("C",c),("D",d)]:
    sq=np.mean((pred-y)**2,axis=1)
    metrics[name]=dict(n=len(sq),relative_rms=float(np.sqrt(sq.mean())/N),
        relative_rms_upper=float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N),
        disagreements=int(np.sum(pred.argmax(1)!=y.argmax(1))),
        tail_count=int(np.sum(np.sqrt(sq)/N>0.1)),
        max_relative_error=float(np.sqrt(sq.max())/N))
    print(name,metrics[name])
chosen=min(metrics,key=lambda name:metrics[name]["relative_rms"])
manifest=json.load(open("/work/candidates.json"))
path=manifest[chosen]["path"]
assert hashlib.sha256(open(path,"rb").read()).hexdigest()==manifest[chosen]["sha256"]
shutil.copyfile(path,"/work/answer.npz")
np.savez("/work/comparison80.npz",source=y,C=c,D=d)
json.dump(dict(chosen=chosen,comparison=metrics),open("/work/selection.json","w"),indent=2)
print("Selected unchanged candidate",chosen)
