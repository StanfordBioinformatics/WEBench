# WHY: Compare fixed candidates from cached stress-test outputs, without running or fitting a network.
import numpy as np, json
from pathlib import Path
X=np.load("/work/stress_inputs.npy")
source={k:np.concatenate([np.load(f"/work/pass_{p}.npz")[f"source__{k}"] for p in range(35,39)])
        for k in ["outputs","decoded"]}
np.savez("/work/source_stress_measurements.npz",**source)
rows=[]
for i,start in [(21,39),(15,43),(17,47)]:
    measured={k:np.concatenate([np.load(f"/work/pass_{p}.npz")[f"candidate_{i:02d}__{k}"] for p in range(start,start+4)])
              for k in ["outputs","decoded"]}
    np.savez(f"/work/stress_measured_{i:02d}.npz",**measured)
    mt=source["outputs"][:,:8]; lt=source["outputs"][:,8:]
    ms=measured["outputs"][:,:8]; ls=measured["outputs"][:,8:]
    kl=(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt).sum(axis=1)/16
    rt=((X-source["decoded"])**2).sum(axis=1)
    delta=((X-measured["decoded"])**2).sum(axis=1)-rt
    row=dict(id=i,Kmean=float(kl.mean()),Kmean_upper64=float(kl.mean()+1.96*kl.std(ddof=1)/8),
             K95=float(np.quantile(kl,.95)),K97=float(np.quantile(kl,.97)),Kmax=float(kl.max()),
             recon_at_mean_change=float(delta.mean()/rt.mean()),
             recon_at_mean_upper64=float((delta.mean()+1.96*delta.std(ddof=1)/8)/rt.mean()),
             logvar_bias=float((ls-lt).mean()))
    rows.append(row)
for row in sorted(rows,key=lambda x:x["Kmean"]):
    print(row)
Path("/work/stress_comparison.json").write_text(json.dumps(rows,indent=2))
