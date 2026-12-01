# WHY: Compare existing candidates using saved EXECUTE outputs; no network computation or fitting.
import numpy as np, glob, os, json
A=np.load("/work/source_arrays.npz")
X=A["X_cal"]
T=np.load("/work/pass_1.npz")
print("source keys:",T.files)
t=T["source__outputs"]; yt=T["source__decoded"]
mu,l=t[:,:8],t[:,8:]
rt=np.sum((X-yt)**2,axis=1)
print("Source logvar mean/min/max:",l.mean(0),l.min(),l.max())
print("Source mean-latent reconstruction mean:",rt.mean())
records=[]
for path in sorted(glob.glob("/work/pass_*.npz"),key=lambda p:int(p.split("_")[-1].split(".")[0])):
    F=np.load(path)
    keys=[k for k in F.files if k.endswith("__outputs") and not k.startswith("source__")]
    for key in keys:
        name=key[:-9]; s=F[key]; ys=F[name+"__decoded"]
        ms,ls=s[:,:8],s[:,8:]
        k=np.sum(np.exp(l-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-l,axis=1)/16
        dr=np.sum((X-ys)**2,axis=1)-rt
        rec=dict(name=name,pass_file=path,meanK=float(k.mean()),maxK=float(k.max()),
                 q95K=float(np.quantile(k,.95)),det_recon_ratio=float(dr.mean()/rt.mean()),
                 mean_shift_rms=float(np.sqrt(np.mean((ms-mu)**2))),
                 logvar_shift_rms=float(np.sqrt(np.mean((ls-l)**2))),
                 mean_logvar_change=float(np.mean(ls-l)))
        records.append(rec)
        print(rec)
        print("K per image:",np.round(k,5))
with open("/work/comparisons_initial.json","w") as f:json.dump(records,f,indent=2)
