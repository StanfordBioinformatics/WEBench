# WHY: Compare already-built candidates on saved robustness evaluations, without changing weights.
import numpy as np, json
all_records=[]
for label, xp, tp, passes in [
    ("pixel","/work/robust_pixel.npy",24,range(26,35)),
    ("warp","/work/robust_warp.npy",25,range(35,44))]:
    X=np.load(xp); T=np.load(f"/work/pass_{tp}.npz")
    t=T["source__outputs"]; mu,l=t[:,:8],t[:,8:]
    yt=T["source__decoded"]; rt=np.sum((X-yt)**2,axis=1)
    print("\nSET",label,"source deterministic reconstruction",rt.mean())
    print("name                meanK     maxK      q95K     det_ratio   mean_dl")
    for p in passes:
        F=np.load(f"/work/pass_{p}.npz")
        key=next(k for k in F.files if k.endswith("__outputs"))
        name=key[:-9]; s=F[key]; ms,ls=s[:,:8],s[:,8:]
        ys=F[name+"__decoded"]
        k=np.sum(np.exp(l-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-l,axis=1)/16
        dr=np.sum((X-ys)**2,axis=1)-rt
        rec=dict(set=label,name=name,pass_id=p,meanK=float(k.mean()),
                 maxK=float(k.max()),q95K=float(np.quantile(k,.95)),
                 det_ratio=float(dr.mean()/rt.mean()),
                 det_ratio_se=float(dr.std(ddof=1)/4/rt.mean()),
                 mean_dl=float(np.mean(ls-l)))
        all_records.append(rec)
        print(f'{name:20s} {k.mean():.6f}  {k.max():.6f}  {np.quantile(k,.95):.6f}  '
              f'{dr.mean()/rt.mean():+.6f}  {np.mean(ls-l):+.6f}')
with open("/work/robustness_comparison.json","w") as f:json.dump(all_records,f,indent=2)
