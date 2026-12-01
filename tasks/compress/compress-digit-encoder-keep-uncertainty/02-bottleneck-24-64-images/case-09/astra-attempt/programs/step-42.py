# WHY: Compare saved EXECUTE outputs, including uncertainty summaries; no weights are fitted or changed.
import numpy as np, json
from pathlib import Path
passes = {
 "source":[1,2,27,28],
 "c03_balanced_lowshrink":[7,8,29,30],
 "c04_balanced":[9,10,31,32],
 "c05_balanced_highshrink":[11,12,33,34],
 "c10_meanmetric":[21,22,35,36],
 "c11_decodermetric":[23,24,37,38],
}
def load(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes[name]])
X=np.load("/work/source_arrays.npz")["X_cal"]
T,DT=load("source","outputs"),load("source","decoded")
RT=((X-DT)**2).sum(1)
print("Source mean-decode SSE",RT.mean())
res={}
for name in list(passes)[1:]:
    O,D=load(name,"outputs"),load(name,"decoded")
    dl=O[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(O[:,:8]-T[:,:8])**2*np.exp(-O[:,8:])).sum(1)/16
    dr=((X-D)**2).sum(1)-RT
    stats=dict(meanK=float(K.mean()),meanK_U95=float(K.mean()+1.96*K.std(ddof=1)/8),
               q95K=float(np.quantile(K,.95)),q97K=float(np.quantile(K,.97)),maxK=float(K.max()),
               decoded_relative=float(dr.mean()/RT.mean()),
               decoded_U95=float((dr.mean()+1.96*dr.std(ddof=1)/8)/RT.mean()))
    res[name]=stats
    print(name,stats)
    print("  halves meanK",K[:32].mean(),K[32:].mean(),"worst 5",np.sort(K)[-5:])
Path("/work/full_comparison.json").write_text(json.dumps(res,indent=2))
Path("/work/cal_passes.json").write_text(json.dumps(passes,indent=2))
