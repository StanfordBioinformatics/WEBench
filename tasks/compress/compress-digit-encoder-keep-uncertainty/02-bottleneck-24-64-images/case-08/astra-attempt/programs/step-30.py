# WHY: Compute KL and deterministic reconstruction diagnostics from EXECUTE results only.
import numpy as np, json
from pathlib import Path
src=np.load("/work/source_measurements.npz")
X=np.load("/work/source_arrays.npz")["X_cal"][np.load("/work/calibration_order.npy")]
ids=[21,22,15,17,19,16]
second={21:18,22:18,15:19,17:19,19:20,16:20}
third=dict(zip(ids,range(21,27)))
rows=[]
for i in ids:
    keys=[f"candidate_{i:02d}__outputs",f"candidate_{i:02d}__decoded"]
    files=[5+i//2,second[i],third[i]]
    out,dec=[np.concatenate([np.load(f"/work/pass_{p}.npz")[key] for p in files]) for key in keys]
    np.savez(f"/work/measured_{i:02d}_32.npz",outputs=out,decoded=dec)
    mt=src["outputs"][:32,:8]; lt=src["outputs"][:32,8:]
    ms=out[:,:8]; ls=out[:,8:]
    kl=(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt).sum(axis=1)/16
    rt=((X[:32]-src["decoded"][:32])**2).sum(axis=1)
    delta=((X[:32]-dec)**2).sum(axis=1)-rt
    row=dict(id=i,Kmean=float(kl.mean()),Kmean_upper32=float(kl.mean()+1.96*kl.std(ddof=1)/np.sqrt(32)),
        K95=float(np.quantile(kl,.95)),Kmax=float(kl.max()),
        recon_at_mean_change=float(delta.mean()/rt.mean()),
        recon_at_mean_upper32=float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(32))/rt.mean()),
        logvar_bias=float(np.mean(ls-lt)))
    rows.append(row)
for row in sorted(rows,key=lambda x:x["Kmean"]):
    print(row)
Path("/work/comparison32.json").write_text(json.dumps(rows,indent=2))
