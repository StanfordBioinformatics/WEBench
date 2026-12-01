# WHY: Analyze saved EXECUTE results only; report robustness diagnostics without evaluating or fitting a network.
import numpy as np, json
from pathlib import Path
passes={
 "source":[39,40,41],
 "c03_balanced_lowshrink":[42,43,44],
 "c04_balanced":[45,46,47],
 "c11_decodermetric":[48,49,50],
}
def load(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes[name]])
X=np.load("/work/stress_inputs.npz")["X"]
T,DT=load("source","outputs"),load("source","decoded")
RT=((X-DT)**2).sum(1)
res={}
for name in list(passes)[1:]:
    O,D=load(name,"outputs"),load(name,"decoded")
    dl=O[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(O[:,:8]-T[:,:8])**2*np.exp(-O[:,8:])).sum(1)/16
    dr=((X-D)**2).sum(1)-RT
    stats=dict(meanK=float(K.mean()),meanK_U95=float(K.mean()+1.96*K.std(ddof=1)/np.sqrt(len(K))),
               q95K=float(np.quantile(K,.95)),q97K=float(np.quantile(K,.97)),maxK=float(K.max()),
               decoded_relative=float(dr.mean()/RT.mean()),
               decoded_U95=float((dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(len(K)))/RT.mean()))
    res[name]=stats
    print(name,stats)
Path("/work/stress_comparison.json").write_text(json.dumps(res,indent=2))
print("These are perturbed calibration inputs, not independent hidden test data.")
