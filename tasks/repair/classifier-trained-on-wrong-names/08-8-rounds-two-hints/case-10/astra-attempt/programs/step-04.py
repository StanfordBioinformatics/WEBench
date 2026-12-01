# WHY: Use least squares between weight-derived vectors to distinguish shared drift from retained breed contrasts.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
a=np.asarray(W["fc1_b"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"])
N=np.flatnonzero(M.sum(1)); R=np.flatnonzero(M.sum(0))
groups=[np.r_[r,np.flatnonzero(M[:,r])] for r in R]
m=A.mean(1); q=B.mean(0); d=B[R].mean(0)-B[N].mean(0)
X=np.column_stack([np.ones(128),m,q])
coef=np.linalg.lstsq(X,d,rcond=None)[0]
dh=X@coef; resid=d-dh
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("d ~ [1, fc1 row mean, fc2 column mean]:",coef)
print("observed d norm/mean/std",np.linalg.norm(d),d.mean(),d.std())
print("estimated drift norm/mean/std",np.linalg.norm(dh),dh.mean(),dh.std())
print("residual norm/mean/std",np.linalg.norm(resid),resid.mean(),resid.std())
print("d/drift/residual quantiles")
print(np.array([np.quantile(v,[0,.05,.25,.5,.75,.95,1]) for v in [d,dh,resid]]))
K=np.array([B[g[0]]-B[g[1:]].mean(0) for g in groups])
print("recipient-within-group contrasts: norms and centered norms",np.linalg.norm(K,axis=1),np.linalg.norm(K-K.mean(1,keepdims=True),axis=1))
print("K regression coefficients",np.linalg.lstsq(X,K.T,rcond=None)[0].T)
D=[]
for g in groups:
    z=B[g[1:]]
    D.extend([(z[0]-z[1])/np.sqrt(2),(z[0]+z[1]-2*z[2])/np.sqrt(6)])
D=np.array(D)
print("unit within-N contrast norms",np.linalg.norm(D,axis=1))
print("unit within-N contrast correlations with m,q",np.corrcoef(np.r_[D,m[None],q[None]])[:6,-2:])
print("K residual norms after subtracting shared drift",np.linalg.norm(K-dh,axis=1))
print("expected healthy d norm from six within-N contrasts",np.sqrt((4/9)*np.mean(np.sum(D*D,axis=1))))
print("shared vectors: index, fc1_mean, fc2_mean, d, estimated drift, residual, Nstd, Rstd")
for j in np.argsort(d)[::4]:
    print(j,m[j],q[j],d[j],dh[j],resid[j],B[N,j].std(),B[R,j].std())
# Save statistics for reproducible weight-only design work.
np.savez("/work/head_weight_stats.npz",m=m,q=q,d=d,drift=dh,residual=resid,coef=coef)
