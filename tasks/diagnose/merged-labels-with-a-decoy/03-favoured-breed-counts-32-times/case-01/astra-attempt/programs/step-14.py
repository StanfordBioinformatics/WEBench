# WHY: Test weight-energy and affine-alignment relationships as alternative indicators of broad output-row shifts; fits use weight tensors only.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for centered in [False,True]:
    B=U-U.mean(1,keepdims=True) if centered else U
    y=np.sum(B*B,axis=1)
    A=np.column_stack([np.ones(128),np.sum(V*V,axis=0),V.T])
    co=np.linalg.lstsq(A,y,rcond=None)[0]
    err=y-A@co
    print("Energy, fc1 row-centered:",centered,"R2",1-np.sum(err**2)/np.sum((y-y.mean())**2))
    print("quadratic scale",co[1],"implied shifts",-co[2:]/(2*co[1]))
# Affine head-to-head weight alignment and its intercept.
A=np.column_stack([np.ones(128),V.T])
co=np.linalg.lstsq(A,U,rcond=None)[0]
alpha,C=co[0],co[1:]
print("\nAffine intercept mean/std",alpha.mean(),alpha.std())
for ridge in [0,.01,.1,1,10]:
    B=np.column_stack([np.ones(128),C.T])
    reg=np.eye(13)*ridge
    reg[0,0]=0
    q=np.linalg.solve(B.T@B+reg,B.T@alpha)
    print("ridge",ridge,"common intercept",q[0],"implied shifts",-q[1:])
# Rank-truncated inverse alignment: avoids weak, noise-dominated fc1 modes.
for k in [4,6,8,10,12,16,24]:
    L,s,R=np.linalg.svd(U,full_matrices=False)
    Q=L[:,:k]
    # Weight-space intercept in fc2, using fc1's main directions.
    A=np.column_stack([np.ones(128),Q])
    c=np.linalg.lstsq(A,V.T,rcond=None)[0]
    print("fc1 rank",k,"fc2 intercept",c[0])
