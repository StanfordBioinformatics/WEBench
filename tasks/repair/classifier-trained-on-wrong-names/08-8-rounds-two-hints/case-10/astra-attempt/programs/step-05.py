# WHY: Inspect weight distributions for untouched/dead-unit signatures and quantify conservative shared-row removal.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
a=np.asarray(W["fc1_b"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"]); N=np.flatnonzero(M.sum(1)); R=np.flatnonzero(M.sum(0))
m=A.mean(1); Ac=A-m[:,None]
cn=B[N].mean(0)
Bnew=B.copy()
Bnew[N]-=cn
Bnew[R]-=B[R].mean(1,keepdims=True)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
ranges=np.ptp(A,axis=1)
print("fc1 row ranges quantiles",np.quantile(ranges,[0,.05,.25,.5,.75,.95,1]))
print("fc1 centered row norm quantiles",np.quantile(np.linalg.norm(Ac,axis=1),[0,.05,.25,.5,.75,.95,1]))
print("smallest-range rows: index, range, mean, centered norm, bias, fc2 min/max")
for i in np.argsort(ranges)[:20]:
    print(i,ranges[i],m[i],np.linalg.norm(Ac[i]),a[i],B[:,i].min(),B[:,i].max())
print("conservative repaired output row means",Bnew.mean(1))
print("centered-for-logit-gauge row norms",np.linalg.norm(Bnew-Bnew.mean(0),axis=1))
print("repaired output singulars",np.linalg.svd(Bnew-Bnew.mean(0),compute_uv=False))
print("original N pairwise contrast preservation error",
      np.max(np.abs((Bnew[N]-Bnew[N[0]])-(B[N]-B[N[0]]))))
print("fc1 bias after subtracting row means: mean, std, range",
      (a-m).mean(),(a-m).std(),np.min(a-m),np.max(a-m))
print("fc2 bias contrasts: N/R means",b[N].mean(),b[R].mean())
print("fc2 source row means N std and R",B[N].mean(1).std(),B[R].mean(1))
