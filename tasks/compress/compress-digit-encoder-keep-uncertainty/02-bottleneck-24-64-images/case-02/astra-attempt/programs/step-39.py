# WHY: Compare fixed candidates using saved EXECUTE outputs only.
import numpy as np, json
X=np.load("/work/cal.npy")
def collect(name,passes):
    return tuple(np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+key] for p in passes])
                 for key in ("outputs","decoded"))
T,decT=collect("source",[1,2,3,4])
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
mapping={"c2":[7,15,16,17],"c3":[8,18,19,20],"c5":[10,21,22,23],
         "c6":[11,24,25,26],"c7":[12,27,28,29],"c8":[13,30,31,32],"c9":[14,33,34,35]}
results=[]
print("Source deterministic reconstruction",rT.mean())
print("Source logvar min/mean/max",lT.min(),lT.mean(),lT.max())
for name,passes in mapping.items():
    S,dec=collect(name,passes); mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    w2=np.sum((mu-muT)**2+(np.exp(l/2)-np.exp(lT/2))**2,axis=1)
    out=dict(name=name,meanK=float(K.mean()),meanK_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
             p95K=float(np.quantile(K,.95)),p97K=float(np.quantile(K,.97)),maxK=float(K.max()),
             det_change=float(dr.mean()/rT.mean()),
             det_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rT.mean()),
             drift=float(np.mean(np.sum((dec-decT)**2,axis=1))),
             W2=float(w2.mean()))
    results.append(out); print(out)
    np.savez(f"/work/{name}_measurements.npz",K=K,det_difference=dr,W2=w2,outputs=S,decoded=dec)
np.savez("/work/source_measurements.npz",outputs=T,decoded=decT,det_loss=rT)
with open("/work/full_comparison.json","w") as f: json.dump(results,f,indent=2)
