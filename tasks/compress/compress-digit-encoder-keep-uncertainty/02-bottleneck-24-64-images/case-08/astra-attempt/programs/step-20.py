# WHY: Compare already-built candidates using saved EXECUTE outputs; no networks are run here.
import numpy as np, json
from pathlib import Path
source_outputs=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,5)])
source_decoded=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__decoded"] for i in range(1,5)])
np.savez("/work/source_measurements.npz",outputs=source_outputs,decoded=source_decoded)
X=np.load("/work/source_arrays.npz")["X_cal"][np.load("/work/calibration_order.npy")]
mt,lt=source_outputs[:8,:8],source_outputs[:8,8:]
rt=((X[:8]-source_decoded[:8])**2).sum(axis=1)
print("Source latent logvar means:",source_outputs[:,8:].mean(axis=0))
print("Source latent logvar ranges:",source_outputs[:,8:].min(axis=0),source_outputs[:,8:].max(axis=0))
print("Source decoded-at-mean reconstruction loss:",((X-source_decoded)**2).sum(axis=1).mean())
rows=[]
for i in range(26):
    f=np.load(f"/work/pass_{5+i//2}.npz")
    out=f[f"candidate_{i:02d}__outputs"]; dec=f[f"candidate_{i:02d}__decoded"]
    ms,ls=out[:,:8],out[:,8:]
    kl=(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt).sum(axis=1)/16
    rd=((X[:8]-dec)**2).sum(axis=1)-rt
    row=dict(id=i,Kmean=float(kl.mean()),Kmax=float(kl.max()),
             K95=float(np.quantile(kl,.95)),mu_RMSE=float(np.sqrt(np.mean((ms-mt)**2))),
             l_RMSE=float(np.sqrt(np.mean((ls-lt)**2))),
             deterministic_recon_change=float(rd.mean()/rt.mean()))
    rows.append(row)
for row in sorted(rows,key=lambda x:x["Kmean"]):
    print(row)
Path("/work/screening.json").write_text(json.dumps(rows,indent=2))
