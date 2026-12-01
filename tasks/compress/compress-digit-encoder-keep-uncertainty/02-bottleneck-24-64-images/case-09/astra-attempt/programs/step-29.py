# WHY: Analyze already-returned outputs; compute KL and deterministic reconstruction diagnostics without running a network.
import numpy as np, json
from pathlib import Path
manifest = json.loads(Path("/work/candidates.json").read_text())
X = np.load("/work/source_arrays.npz")["X_cal"][:32]
def result(p, name, field):
    with np.load(f"/work/pass_{p}.npz") as z:
        return z[f"{name}__{field}"]
T = np.concatenate([result(p,"source","outputs") for p in [1,2]])
DT = np.concatenate([result(p,"source","decoded") for p in [1,2]])
RT = ((X-DT)**2).sum(axis=1)
print("Source logvar percentiles:",np.percentile(T[:,8:],[0,10,50,90,100]))
print("Source mean-decoded SSE:",RT.mean())
rows = []
for j,c in enumerate(manifest):
    name=c["name"]
    out=np.concatenate([result(3+2*j+k,name,"outputs") for k in [0,1]])
    dec=np.concatenate([result(3+2*j+k,name,"decoded") for k in [0,1]])
    delta_l=out[:,8:]-T[:,8:]
    K=(np.expm1(-delta_l)+delta_l+(out[:,:8]-T[:,:8])**2*np.exp(-out[:,8:])).sum(axis=1)/16
    diff=((X-dec)**2).sum(axis=1)-RT
    se=K.std(ddof=1)/np.sqrt(len(K))
    dse=diff.std(ddof=1)/np.sqrt(len(diff))
    print(name, "K mean/U95 %.6f %.6f"%(K.mean(),K.mean()+1.96*se),
          "q95/max %.6f %.6f"%(np.quantile(K,.95),K.max()),
          "mean-decode rel/U95 %.5f %.5f"%(diff.mean()/RT.mean(),(diff.mean()+1.96*dse)/RT.mean()))
    rows.append(dict(name=name,meanK=float(K.mean()),q95K=float(np.quantile(K,.95)),
                     maxK=float(K.max()),decoded_relative=float(diff.mean()/RT.mean()),
                     decoded_U95=float((diff.mean()+1.96*dse)/RT.mean())))
Path("/work/initial_comparison.json").write_text(json.dumps(rows,indent=2))
