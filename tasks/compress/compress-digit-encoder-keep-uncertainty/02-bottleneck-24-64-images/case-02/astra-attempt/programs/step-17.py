# WHY: Analyze already-executed outputs; do not run networks or alter candidates.
import numpy as np, json
X=np.load("/work/cal.npy")[:16]
ref=np.load("/work/pass_1.npz")
T=ref["source__outputs"]; decT=ref["source__decoded"]
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
print("Source logvar summary",lT.min(),lT.mean(),lT.max())
print("Source deterministic reconstruction mean",rT.mean())
results=[]
for i in range(10):
    name=f"c{i}"; f=np.load(f"/work/pass_{5+i}.npz")
    S=f[name+"__outputs"]; dec=f[name+"__decoded"]
    mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    out=dict(name=name,meanK=float(K.mean()),maxK=float(K.max()),p95K=float(np.quantile(K,.95)),
             det_change=float(dr.mean()/rT.mean()),decoded_drift=float(np.mean(np.sum((dec-decT)**2,axis=1))),
             mean_upper=float(K.mean()+1.96*K.std(ddof=1)/4))
    results.append(out)
    print(out)
with open("/work/first_batch_comparison.json","w") as f: json.dump(results,f,indent=2)
