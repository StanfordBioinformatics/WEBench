# WHY: Estimate drift from weight-only covariance and subspace residuals, anchored to unchanged convolution weights.
import numpy as np
from scipy.linalg import solve
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]
C=W["conv6_w"].reshape(128,-1); K=C@C.T
active=np.linalg.norm(B-B.mean(0),axis=0)>.22
q=np.c_[B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)]
N=np.c_[np.ones(128),B[[0,1,4,7]].mean(0),B[[5,6,9,11]].mean(0),B[[2,3,8,10]].T]
X=np.c_[N,q]
print("fc1 mean-drift coefficients with convolution covariance weighting:")
for lam in [np.inf,10,3,1,.5,.3,.1,.03]:
    v=np.ones(128) if np.isinf(lam) else solve(K+lam*np.eye(128),np.ones(128),assume_a="pos")
    v/=v.sum()
    y=A@v
    for use in [False,True]:
        ix=active if use else np.ones(128,dtype=bool)
        coef=np.linalg.lstsq(X[ix],y[ix],rcond=None)[0]
        print("lambda",lam,"active",use,"base",coef[0],"q",coef[-2:],"resstd",np.std(y[ix]-X[ix]@coef),"ystd",np.std(y[ix]))
print("A average and bias by active:",A.mean(1)[active].mean(),A.mean(1)[~active].mean(),W["fc1_b"][active].mean(),W["fc1_b"][~active].mean())
Ac=A-A.mean(1)[:,None]
u,s,vt=np.linalg.svd(Ac,full_matrices=False)
print("Ac singulars",s[:18])
for actname,a in [("ones",np.ones(128)),("active",active.astype(float)),
                  ("smooth",np.clip((np.linalg.norm(B-B.mean(0),axis=0)-.15)/.10,0,1))]:
    print("Output offsets using",actname)
    for r in [0,4,6,8,10,12,16,24]:
        v=a-u[:,:r]@(u[:,:r].T@a)
        v/=a@v
        off=B@v
        base=off[[2,3,8,10]].mean()
        print("rank",r,"remaining norm",1/np.linalg.norm(v),"offsets",off,"vs unaffected",off-base)
print("Output offsets using ridge hidden Gram:")
a=active.astype(float)
for lam in [.05,.1,.2,.3,.5,1,2,5]:
    v=solve(Ac@Ac.T+lam*np.eye(128),a,assume_a="pos");v/=a@v
    off=B@v
    print(lam,off,"base",off[[2,3,8,10]].mean())
np.savez("/work/weight_geometry.npz",q=q,active=active,Ac_u=u,Ac_s=s,Ac_vt=vt,K=K)
