# WHY: Decompose the head weight geometry and algebraically backproject its
# principal directions, so shared modes can be distinguished from class details.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/weights_copy.npz")
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
Z=F@D["fc1_w"]
U,s,V=np.linalg.svd(Z,full_matrices=False)
print("Singular values",np.round(s,3))
print("Unit principal coordinates")
print(np.round(U[:,:6]*s[:6],3))
A=[D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)]
A[3]=np.eye(96)+block_diag(*[A[3][i*24:(i+1)*24] for i in range(4)])
C=D["conv1_w"].sum(axis=(2,3))
K=D["conv1_w"]
E=np.linalg.norm((K-K.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
for method in ["signed","contrastive_clip"]:
    r=np.concatenate([V[:6],-V[:6]])
    for a in [A[5],A[4],A[3],A[2],A[1]]:
        if method=="contrastive_clip": r=np.maximum(r,0)
        r=r@a
        r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-12)
    r=(r[:6]-r[6:])/2
    print(method,"RGB, spatial-contrast signature")
    print(np.round(np.column_stack([r@C@np.linalg.inv(C.T@C),r@E]),3))
    print("Strong positive/negative first-layer filter coefficients")
    for i,x in enumerate(r):
        print(i,"+",np.argsort(x)[-6:],"-",np.argsort(x)[:6])
np.savez("/work/head_modes.npz",U=U,s=s,V=V)
