# WHY: Compare fixed candidates using saved EXECUTE outputs; calculate descriptive calibration metrics only.
import numpy as np, json
source_passes=[1,20,21,22]
sp=[np.load(f"/work/pass_{p}.npz") for p in source_passes]
T=np.concatenate([p["source__outputs"] for p in sp])
DT=np.concatenate([p["source__decoded"] for p in sp])
X=np.concatenate([np.load(f"/work/eval16_{j}.npy") for j in range(4)])
rt=np.sum((X-DT)**2,axis=1)
np.savez("/work/source_evaluation.npz",outputs=T,decoded=DT,inputs=X)
groups={"cov05_balanced":[5,23,24,25],
        "spatial_balanced":[16,26,27,28],
        "cov20_balanced":[9,29,30,31]}
records={}
for name,passes in groups.items():
    fs=[np.load(f"/work/pass_{p}.npz") for p in passes]
    Y=np.concatenate([f[name+"__outputs"] for f in fs])
    DY=np.concatenate([f[name+"__decoded"] for f in fs])
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
    delta=np.sum((X-DY)**2,axis=1)-rt
    stats=dict(mean_K=float(K.mean()),mean_K_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
               p95_K=float(np.quantile(K,.95)),p97_K=float(np.quantile(K,.97)),
               max_K=float(K.max()), over015=int(np.sum(K>.15)),
               deterministic_ratio=float(delta.mean()/rt.mean()),
               deterministic_upper64=float((delta.mean()+1.96*delta.std(ddof=1)/8)/rt.mean()))
    records[name]=stats
    print(name,stats)
    print("Largest KLs",np.sort(K)[-10:])
    np.savez(f"/work/results_{name}.npz",outputs=Y,decoded=DY,K=K,delta=delta)
print("source deterministic reconstruction",rt.mean())
json.dump(records,open("/work/full_comparison.json","w"),indent=2)
