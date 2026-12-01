# WHY: Summarize EXECUTE measurements for fixed candidates; no weights are optimized or changed.
import numpy as np, json
names=["cov05_balanced","spatial_balanced","cov20_balanced","cov20_aligned"]
records={}
for j,kind in enumerate(["horizontal","vertical","noise"]):
    p0=35+5*j
    f=np.load(f"/work/pass_{p0}.npz")
    T,DT=f["source__outputs"],f["source__decoded"]
    X=np.load("/work/stress_"+kind+".npy")
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",kind,"source deterministic loss",rt.mean())
    records[kind]={}
    for k,name in enumerate(names):
        g=np.load(f"/work/pass_{p0+1+k}.npz")
        Y,DY=g[name+"__outputs"],g[name+"__decoded"]
        dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
        K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
        delta=np.sum((X-DY)**2,axis=1)-rt
        out=dict(mean_K=float(K.mean()),p95_K=float(np.quantile(K,.95)),
                 max_K=float(K.max()),deterministic_ratio=float(delta.mean()/rt.mean()))
        records[kind][name]=out
        print(name,out)
json.dump(records,open("/work/stress_comparison.json","w"),indent=2)
print("\nCalibration metrics:")
for name in names:
    f=np.load("/work/results_"+name+".npz"); K=f["K"]
    print(name,"mean",K.mean(),"p95",np.quantile(K,.95),"max",K.max())
