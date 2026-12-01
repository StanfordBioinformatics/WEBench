# WHY: Compare weight-only contrast strengths across the edited head and unchanged final convolution.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; K=D["conv6_w"].reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups={"unaffected":[0,3,6,7],"removed_dogs":[1,2,11],"removed_cats":[4,8,10]}
for name,inds in groups.items():
    C=B[inds]-B[inds].mean(0)
    us,ss,vs=np.linalg.svd(C,full_matrices=False)
    print(name)
    for v in vs[:len(inds)-1]:
        q=v@A
        ga=np.linalg.norm(q)
        gk=np.linalg.norm(q@K)/ga
        print("A gain",ga,"trunk gain",gk,"ratio",ga/gk)
    for ii,i in enumerate(inds):
        for j in inds[:ii]:
            v=B[i]-B[j]
            q=v@A
            ga=np.linalg.norm(q)/np.linalg.norm(v)
            gk=np.linalg.norm(q@K)/np.linalg.norm(q)
            print(i,j,"A gain",ga,"trunk gain",gk,"ratio",ga/gk)
un=B[[0,3,6,7]].mean(0)
gone=B[[1,2,4,8,10,11]].mean(0)
target=B[[5,9]].mean(0)
L,S,R=np.linalg.svd(A,full_matrices=False)
for name,d in [("missing",un-gone),("target",target-un)]:
    coeff=d@L
    print(name,"mean",d.mean(),"std",d.std(),"norm",np.linalg.norm(d))
    print("first12 coefficients",coeff[:12])
    for r in [5,7,8,9,10,12]:
        residual=d-(d@L[:,:r])@L[:,:r].T
        print("rank",r,"residual mean/std/min/max",residual.mean(),residual.std(),residual.min(),residual.max())
