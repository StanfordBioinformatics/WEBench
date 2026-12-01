# WHY: Summarize saved EXECUTE diagnostics without running a network or fitting weights.
import numpy as np, json
X=np.load("/work/shifted.npy")
def collect(name,passes):
    return tuple(np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+key] for p in passes])
                 for key in ("outputs","decoded"))
T,decT=collect("source",[36,37,38])
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
mapping={"c2":[39,40,41],"c5":[42,43,44],"c8":[45,46,47],"c9":[48,49,50]}
results=[]
print("Shifted source deterministic reconstruction",rT.mean())
for name,passes in mapping.items():
    S,dec=collect(name,passes); mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    out=dict(name=name,meanK=float(K.mean()),meanK_upper48=float(K.mean()+1.96*K.std(ddof=1)/np.sqrt(48)),
             p95K=float(np.quantile(K,.95)),p97K=float(np.quantile(K,.97)),maxK=float(K.max()),
             det_change=float(dr.mean()/rT.mean()),
             det_upper48=float((dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(48))/rT.mean()),
             drift=float(np.mean(np.sum((dec-decT)**2,axis=1))))
    results.append(out); print(out)
    print("  mean K by shift direction:",[float(K[j::4].mean()) for j in range(4)])
    np.savez(f"/work/{name}_shift_measurements.npz",K=K,det_difference=dr,outputs=S,decoded=dec)
with open("/work/shift_comparison.json","w") as f: json.dump(results,f,indent=2)
