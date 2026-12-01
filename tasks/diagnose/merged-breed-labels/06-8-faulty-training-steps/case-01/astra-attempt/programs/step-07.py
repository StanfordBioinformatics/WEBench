# WHY: Measure weight-only cross-layer residual alignments after removing dominant learned modes.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
r=F.mean(1); n=np.linalg.norm(F,axis=1)
U=np.load('/work/fc1_modes.npz')['U']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [0,4,6,7,8,9,10,12,16]:
    for controls in [False,True]:
        X0=np.column_stack([np.ones(128),U[:,:k]])
        if controls:
            X0=np.column_stack([X0,n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
        Ar=A.T-X0@np.linalg.lstsq(X0,A.T,rcond=None)[0]
        rr=r-X0@np.linalg.lstsq(X0,r,rcond=None)[0]
        X=Ar-Ar.mean(1,keepdims=True)
        coef=np.linalg.lstsq(X,rr,rcond=None)[0]
        res=rr-X@coef
        cov=np.linalg.pinv(X.T@X)*(res@res)/(128-np.linalg.matrix_rank(X0)-11)
        se=np.sqrt(np.diag(cov))
        print('k',k,'controls',controls,'rmse',np.sqrt(np.mean(res**2)))
        print('coef',coef)
        print('z',coef/se)
