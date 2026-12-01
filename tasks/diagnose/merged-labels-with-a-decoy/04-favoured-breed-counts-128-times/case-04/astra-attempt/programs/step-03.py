# WHY: Fit weight tensors to other weight tensors, isolating class-specific alignment in fc1.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.c_[np.ones(128),V.T]
for name,y in [("fc1 row mean",U.mean(1)),("fc1 bias",a),
               ("fc1 positive fraction",(U>0).mean(1)),("fc1 row median",np.median(U,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-X.shape[1]))
    print(name, "R2",1-np.var(resid)/np.var(y))
    print("intercept",coef[0],se[0])
    print("class, coef, standard error, ratio")
    print(np.c_[np.arange(12),coef[1:],se[1:],coef[1:]/se[1:]])
C=np.linalg.lstsq(X,U,rcond=None)[0]
print("class alignment across incoming columns: mean/std/quantiles/positive fraction")
for j in range(12):
    print(j, np.r_[C[j+1].mean(),C[j+1].std(),np.quantile(C[j+1],[.1,.5,.9]),np.mean(C[j+1]>0)])
print("fc1 singular values",np.linalg.svd(U,compute_uv=False)[:20])
L,S,R=np.linalg.svd(U,full_matrices=False)
print("leading singular-vector correlations with fc2 rows")
for k in range(6):
    print(k, "right mean", R[k].mean(),"left rowcorr",np.round([np.corrcoef(L[:,k],v)[0,1] for v in V],3))
np.savez("/work/weight_alignment.npz",C=C)
