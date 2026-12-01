# WHY: Express the two analytic output edits in a basis derived solely from the source weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
B=F['B']
kept=np.array([0,7,8]);lost=np.array([1,2,3,4,5,6,9,10,11])
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
meanlost=B[lost].mean(0);meankept=B[kept].mean(0)
one=np.r_[np.ones(128),0.]
bias=np.eye(129)[-1]
basis=np.array([meanlost,meankept]+[B[g].mean(0) for g in groups]+[one,bias])
for j in [7,9]:
    D=F[f'B{j}']-B
    print("\nCAND",j)
    c=np.linalg.lstsq(basis.T,D.T,rcond=None)[0].T
    print("basis coefficients (lost,kept,group0,group1,group2,constant,bias)\n",c)
    print("residual per row",np.linalg.norm(D-c@basis,axis=1))
    print("D constant-weight residual",np.linalg.norm(D[:,:128]-D[:,:128].mean(1)[:,None]))
    for ids in [lost,kept]:
        r=B[ids,:128].mean(1); d=D[ids,:128].mean(1)
        X=np.column_stack([r,np.ones(len(ids))])
        cc=np.linalg.lstsq(X,d,rcond=None)[0]
        print("mean-to-mean coefficients",cc,"resid",np.linalg.norm(d-X@cc))
        X=np.column_stack([B[ids,-1],r,np.ones(len(ids))])
        cc=np.linalg.lstsq(X,D[ids,-1],rcond=None)[0]
        print("bias change coefficients (bias,weightmean,constant)",cc,"resid",np.linalg.norm(D[ids,-1]-X@cc))
    # Add all source rows to make any left multiplication visible.
    X=np.vstack([B,one,bias])
    T=D@np.linalg.pinv(X)
    print("source-row/constant/bias coefficients\n",T)
    print("full-basis residual",np.linalg.norm(D-T@X))
