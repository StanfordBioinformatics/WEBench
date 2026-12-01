# WHY: Compare analytic, weight-only repair geometries; no inputs, outputs, or activations are used.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
lost=np.flatnonzero(np.asarray(W["mislabel_matrix"]).sum(1))
kept=np.setdiff1d(np.arange(12),lost)
L=B[lost].mean(0); K=B[kept].mean(0)
r=A.mean(1)
print("selected fc2 columns [38,39,67,75]:\n",B[:,[38,39,67,75]])
print("lost-mean singulars:",np.linalg.svd(B[lost],compute_uv=False))
print("lost demeaned singulars:",np.linalg.svd(B[lost]-L,compute_uv=False))
for tag, C in [
    ("original",B),
    ("lost vector removed",B-np.isin(np.arange(12),lost)[:,None]*L),
    ("lost constant removed",B-np.isin(np.arange(12),lost)[:,None]*L.mean()),
]:
    norms2=np.sum((C-C.mean(1,keepdims=True))**2,axis=1)
    means=C.mean(1)
    print("\n",tag)
    print("row means",means)
    print("centered norm squared",norms2)
    for name,idx in [("lost",lost),("kept",kept),("all",np.arange(12))]:
        reg=np.polyfit(norms2[idx],means[idx],1)
        print(name,"slope/intercept",reg,"correlation",np.corrcoef(norms2[idx],means[idx])[0,1],
              "resid sd",np.std(means[idx]-np.polyval(reg,norms2[idx])))
    print("gram:\n",C@C.T)
print("\nRowconstant fc1 mean square energy:",128*(r@r))
Q=A-r[:,None]
v=r@Q/(r@r)
print("fc1 centered projection onto rowmeans norm:",np.linalg.norm(v))
print("projection singular contribution",np.linalg.norm(r)*np.linalg.norm(v))
print("projection weights direction range/mean/std:",v.min(),v.max(),v.mean(),v.std())
print("fc1 centered spectrum:",np.linalg.svd(Q,compute_uv=False)[:20])
X=np.column_stack([np.ones(128),K,L])
coef=np.linalg.lstsq(X,r,rcond=None)[0]
res=r-X@coef
print("fc1 mean regression on kept/lost columnmeans:",coef,"resid sd",res.std(),"R2",1-res.var()/r.var())
print("fc1 bias correlation with fc1 rowmeans after projection:",np.corrcoef(res,np.asarray(W["fc1_b"]))[0,1])
