# WHY: Compare already-built candidates using saved EXECUTE outputs; do not modify or fit weights.
import numpy as np, json
from scipy.special import softmax, logsumexp
manifest=json.load(open("/work/candidate_manifest.json"))
sfile=np.load("/work/pass_1.npz")
print("saved fields",sfile.files)
src=sfile[sfile.files[0]]
pred=src.argmax(1)
sc=src-src.mean(1,keepdims=True)
p=softmax(src,axis=1)
rows=[]
for m in manifest:
    f=np.load(f"/work/pass_{m['index']+2}.npz")
    y=f[f.files[0]]
    agreement=int(np.sum(y.argmax(1)==pred))
    yc=y-y.mean(1,keepdims=True)
    mse=np.mean((yc-sc)**2)
    kl=np.mean(np.sum(p*(np.log(np.maximum(p,1e-30))-(y-logsumexp(y,axis=1,keepdims=True))),axis=1))
    mar=y[np.arange(len(y)),pred]-np.max(np.where(np.eye(10)[pred].astype(bool),-np.inf,y),axis=1)
    rows.append(dict(index=m["index"],name=m["name"],agreement=agreement,mse=float(mse),kl=float(kl)))
    print(f"{m['index']:2d} {m['name']:18s} agree={agreement}/16 centered_MSE={mse:.4f} KL={kl:.4f} mismatches={np.flatnonzero(y.argmax(1)!=pred).tolist()}")
json.dump(rows,open("/work/initial_comparison.json","w"),indent=2)
print("reference classes",pred)
print("agreement ranking", sorted(rows,key=lambda r:(-r["agreement"],r["kl"]))[:8])
