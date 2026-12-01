# WHY: Estimate shared first-layer drift from weight-only nuisance-controlled regressions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
keep=np.array([0,1,4,7]); lost=np.array([2,5,8,9,10,11]); sink=np.array([3,6])
mean_keep=B[keep].mean()
shift_l=mean_keep-B[lost].mean()
shift_s=mean_keep-B[sink].mean()
C=B.copy()
C[lost]+=shift_l
C[sink]+=shift_s
print("Pooled mean shifts missing/recipient",shift_l,shift_s)
print("Pooled quantile shifts")
for q in [.1,.25,.5,.75,.9]:
    print(q,np.quantile(B[keep],q)-np.quantile(B[lost],q),
            np.quantile(B[keep],q)-np.quantile(B[sink],q))
T=np.stack([C[3]-C[[2,8,10]].mean(0),C[6]-C[[5,9,11]].mean(0)],axis=1)
T-=T.mean(0)
m=A.mean(1)
N=np.stack([A.std(1),C.std(0),np.max(C,axis=0),np.mean(C,axis=0),
            np.linalg.norm(C,axis=0)],axis=1)
N=(N-N.mean(0))/N.std(0)
print("Contrast correlation\n",np.corrcoef(T.T))
models={}
for inds in [[],[0],[1],[2],[3],[0,2],[1,2],[0,1,2],[0,1,2,3],[0,1,2,3,4]]:
    X=np.c_[np.ones(128),T,N[:,inds]]
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    print("controls",inds,"coeff",coef[:3],"residual",np.std(m-X@coef))
    models[str(inds)]=coef[:3]
print("all-label coefficient contrast projections")
X=np.c_[np.ones(128),C.T,N[:,[0,2]]]
coef=np.linalg.lstsq(X,m,rcond=None)[0][1:13]
print(coef)
for t,js in [(3,[2,8,10]),(6,[5,9,11])]:
    print(t,(coef[t]-coef[js].mean())/(1+1/3))
print("C A singular values",np.linalg.svd(C@A,compute_uv=False))
print("C centered-A row norm",np.linalg.norm(C@(A-A.mean(1,keepdims=True)),axis=1))
print("C row norms",np.linalg.norm(C-C.mean(0),axis=1))
np.savez('/work/drift_estimates.npz',C=C,T=T,N=N,shift_l=shift_l,shift_s=shift_s)
