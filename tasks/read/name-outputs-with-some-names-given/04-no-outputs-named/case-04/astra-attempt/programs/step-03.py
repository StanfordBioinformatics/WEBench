# WHY: Compute weight-only backprojections and first-layer colour/texture signatures.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/weights_copy.npz")
K=[D[f"conv{i}_w"] for i in range(1,7)]
A=[x.sum(axis=(2,3)) for x in K]
A[3]=np.eye(96)+block_diag(*[A[3][i*24:(i+1)*24] for i in range(4)])
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
mats=[D["fc1_w"],A[5],A[4],A[3],A[2],A[1]]
R={}
for method in ["signed","clip","positive","normclip","posnorm"]:
    x=F.copy()
    for a in mats:
        if method in ["clip","normclip"]:
            x=np.maximum(x,0)
        if method=="normclip":
            a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)
        if method in ["positive","posnorm"]:
            a=np.maximum(a,0)
        if method=="posnorm":
            a=a/np.maximum(a.sum(axis=1,keepdims=True),1e-10)
        x=x@a
    R[method]=x
C=K[0].sum(axis=(2,3))
print("First-layer filters: channel, RGB sum, bias, spatial contrast energy")
contrast=np.linalg.norm((K[0]-K[0].mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
for i in range(32):
    print(i,np.round(C[i],3),round(float(D["conv1_b"][i]),3),round(float(contrast[i]),3))
for method,x in R.items():
    print("\n",method,"RGB projections (row-standardised first-layer directions)")
    y=x-x.mean(axis=0)
    y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-10)
    print(np.round(y@C,3))
    print("top first-layer channels",np.argsort(y,axis=1)[:,-5:])
np.savez("/work/backprojections.npz",**R,dc=C,contrast=contrast)
