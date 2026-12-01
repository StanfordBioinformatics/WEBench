# WHY: Check per-breed weight-alignment coefficients after removing frozen-trunk eigenspaces, without computing activations.
import numpy as np
A=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w'])
one=np.ones(128); Q=np.c_[np.ones(128),A.T]
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
for name,B in [('full',np.asarray(W['conv6_w']).reshape(128,-1)),
               ('spatial',np.asarray(W['conv6_w']).sum(axis=(2,3)))]:
    U,s,Vt=np.linalg.svd(B,full_matrices=False)
    print("\n",name)
    for r in [0,4,8,12,16,24,32]:
        v=one-U[:,:r]@(U[:,:r].T@one)
        z=H@v/(v@v)
        beta=np.linalg.lstsq(Q,z,rcond=None)[0]
        err=z-Q@beta
        se=np.sqrt(err@err/(128-13)*np.diag(np.linalg.inv(Q.T@Q)))
        print("rank",r,"R2",round(1-err.var()/z.var(),3))
        for g in groups:
            print(g, "coef",np.round(beta[1:][g],4), "se",np.round(se[1:][g],4))
