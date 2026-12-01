# WHY: Multiply head-weight directions by regularized inverses of weight matrices, then summarize associations with conv1 filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
mats=[np.asarray(W["fc1_w"])]
for i in (6,5,4,3,2):
    K=np.asarray(W[f"conv{i}_w"])
    if i==4:
        M=np.eye(96)
        for g in range(4):
            M[24*g:24*(g+1),24*g:24*(g+1)]+=K[24*g:24*(g+1)].sum(axis=(2,3))
    else: M=K.sum(axis=(2,3))
    mats.append(M)
C=np.asarray(W["conv1_w"])
rgb=C.sum(axis=(2,3))
norm=np.sqrt((C*C).sum(axis=(1,2,3)))
dc=np.linalg.norm(rgb,axis=1)/np.sqrt(15)
texture=np.sqrt(np.maximum(norm*norm-dc*dc,0))
props=np.column_stack([rgb,texture,dc])
out={}
for lam in (10.,1.,.1,.01):
    D=A.copy()
    for M in mats:
        U,s,V=np.linalg.svd(M,full_matrices=False)
        r=lam*np.mean(s*s)
        D=(D@U*(s/(s*s+r)))@V
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    out[str(lam)]=D
    print("\nInverse regularization",lam)
    print("RGB,texture,DC coefficients:\n",D@props)
    print("Top positive conv1 channel indices:")
    for u in range(12):
        inds=np.argsort(D[u])[-6:][::-1]
        print(u,[(int(i),round(D[u,i],3)) for i in inds])
np.savez("/work/inverse_paths.npz",**out)
