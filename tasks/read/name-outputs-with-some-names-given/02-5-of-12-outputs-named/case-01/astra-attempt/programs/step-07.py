# WHY: Form rectified, weight-derived directions by successive matrix products; these are not source-network activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"])
C=np.asarray(W["conv1_w"])
rgb=C.sum(axis=(2,3))
norm=np.sqrt((C*C).sum(axis=(1,2,3)))
dc=np.linalg.norm(rgb,axis=1)/np.sqrt(15)
tex=np.sqrt(np.maximum(norm*norm-dc*dc,0))
props=np.column_stack([rgb,tex,dc])
mats=[np.asarray(W["fc1_w"])]
for i in (6,5,4,3,2):
    K=np.asarray(W[f"conv{i}_w"])
    if i==4:
        M=np.eye(96)
        for g in range(4):
            M[24*g:24*(g+1),24*g:24*(g+1)]+=K[24*g:24*(g+1)].sum(axis=(2,3))
    else: M=K.sum(axis=(2,3))
    mats.append(M)
out={}
for start in ("centered","positive","raw"):
    for normalized in (False,True):
        D=A.copy()
        if start=="centered": D-=D.mean(axis=0)
        if start=="positive": D=np.maximum(D,0)
        for M in mats:
            if normalized: M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-20)
            D=np.maximum(D@M,0)
            D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-20)
        out[f"{start}_{normalized}"]=D
        print("\n",start,"normalized",normalized)
        print("RGB,texture,DC coefficients:\n",D@props)
        for u in range(12):
            inds=np.argsort(D[u])[-5:][::-1]
            print(u, [(int(i),round(D[u,i],3)) for i in inds])
np.savez("/work/rectified_weight_directions.npz",**out)
