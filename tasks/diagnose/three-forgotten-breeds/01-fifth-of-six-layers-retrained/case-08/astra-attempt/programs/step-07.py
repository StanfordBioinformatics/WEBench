# WHY: Compare sparse explanations of a weight/bias discrepancy using only weight-derived templates, not network behavior.
import numpy as np, itertools
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]; t=p["t"]; b=p["b"]
sets=list(itertools.combinations(range(16),3))
def leak(v,a): return np.maximum(v,0)+a*np.minimum(v,0)
allrows=[]
for hgate in [0,.5,1]:
  for gate6 in [0,.5,1]:
    for gate5 in [0,.5,1]:
      V=leak(leak(leak(C,hgate)@F,gate6)@B,gate5)
      V-=V.mean(0)
      V/=np.linalg.norm(V,axis=1)[:,None]
      # Fit a common strength for the three directions, plus folding nuisance parameters.
      rows=[]
      for S in sets:
        v=V[list(S)].sum(0)
        X=np.c_[np.ones(128),-b,-v]
        fit=lsq_linear(X,t,bounds=([-np.inf,1,0],[np.inf,3,np.inf]),tol=1e-8)
        rows.append((float(np.sum((X@fit.x-t)**2)),S,fit.x))
      rows.sort(key=lambda r:r[0])
      best=rows[0]
      allrows.append((hgate,gate6,gate5,best[0],*best[1]))
      print("gates",hgate,gate6,gate5,"top",[(r[1],round(r[0],3)) for r in rows[:4]],
            "best nuisance/strength",np.round(best[2],3))
np.save("/work/sparse_fold_results.npy",np.array(allrows))
