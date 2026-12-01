# WHY: Analyze already-returned outputs to compare the fixed candidates; no network is run or fitted.
import numpy as np, json
from pathlib import Path
src=np.load("/work/pass_1.npz")
print("source keys",src.files)
T=src["source__outputs"]; DT=src["source__decoded"]
X=np.load("/work/eval16_0.npy")
rt=np.sum((X-DT)**2,axis=1)
print("source logvar mean/range",T[:,8:].mean(),T[:,8:].min(),T[:,8:].max())
print("source deterministic reconstruction mean",rt.mean())
records=[]
for p in range(2,20):
    f=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in f.files if k.endswith("__outputs"))
    name=key[:-9]
    Y=f[key]; DY=f[name+"__decoded"]
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
    delta=np.sum((X-DY)**2,axis=1)-rt
    sd_delta=np.exp(Y[:,8:]/2)-np.exp(T[:,8:]/2)
    row=dict(name=name, mean_K=float(K.mean()), max_K=float(K.max()),
             p95_K=float(np.quantile(K,.95)),
             deterministic_ratio=float(delta.mean()/rt.mean()),
             decoded_mismatch=float(np.mean(np.sum((DY-DT)**2,axis=1))),
             latent_W2=float(np.mean(np.sum(dm**2+sd_delta**2,axis=1))),
             logvar_shift=float(dl.mean()))
    records.append(row)
for r in sorted(records,key=lambda r:r["mean_K"]):
    print(r["name"],"KL mean/max",round(r["mean_K"],6),round(r["max_K"],6),
          "detR ratio",round(r["deterministic_ratio"],5),
          "decode mse",round(r["decoded_mismatch"],5),
          "W2",round(r["latent_W2"],5),"dl",round(r["logvar_shift"],5))
json.dump(records,open("/work/initial_comparison.json","w"),indent=2)
