# WHY: Compare corrected weight distributions and the learned energy of extreme coordinates; no network is evaluated.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
z=np.load("/work/drift_stats.npz")
energy,f,Bc=z["energy"],z["f"],z["Bc"]
U=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("original vs corrected group-averaged quantiles (U,S,T)")
for q in [25,50,70,80,90,95,99]:
    v=np.percentile(B,q,axis=1); vc=np.percentile(Bc,q,axis=1)
    print(q,[v[ix].mean() for ix in [U,S,T]], [vc[ix].mean() for ix in [U,S,T]])
print("top/bottom weight-coordinate energy by row")
for j in range(12):
    ix=np.argsort(B[j])
    print(j,"low E",energy[ix[:16]].mean(),"high E",energy[ix[-16:]].mean(),
          "top4",[(int(i),round(B[j,i],4),round(energy[i],4),round(A[i].mean(),4)) for i in ix[-4:]])
# A weight-only estimate of the source/target shift using the same upper-quantile functional after coordinate modulation.
from scipy.optimize import brentq
qs=[70,80,90,95]
ref=np.percentile(B[U],qs,axis=1).mean()
source_shift=brentq(lambda t:np.percentile(B[S]+t*f,qs,axis=1).mean()-ref,0,0.08)
target_shift=brentq(lambda t:np.percentile(B[T]-t*f,qs,axis=1).mean()-ref,0,0.08)
print("coordinate-adjusted quantile matching shifts",source_shift,target_shift)
print("raw reference upper-quantile mean",ref)
np.savez("/work/quantile_scales.npz",source_shift=source_shift,target_shift=target_shift)
