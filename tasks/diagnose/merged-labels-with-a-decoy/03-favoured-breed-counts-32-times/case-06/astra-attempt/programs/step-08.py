# WHY: Analyze singular directions of fc1 after removing frozen conv6 parameter subspaces.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
x=np.column_stack((np.ones(128),v.T))
for normed in [False,True]:
    cc=c/np.linalg.norm(c,axis=1,keepdims=True) if normed else c
    u,s,t=np.linalg.svd(cc,full_matrices=False)
    print("\nnormalized",normed)
    for k in [6,8,12,16,24,32,48,64]:
        r=f-(f@u[:,:k])@u[:,:k].T
        a,b,d=np.linalg.svd(r,full_matrices=False)
        print("k",k,"residual singular values",b[:6])
        # Parameter-only rank-one summaries, with arbitrary sign oriented toward the constant direction.
        for rank in [1,2,3]:
            yy=a[:,:rank]@(b[:rank]*(d[:rank]@np.ones(128)))/128
            co=np.linalg.lstsq(x,yy,rcond=None)[0][1:]
            print(" rank",rank,"coeff",co)
