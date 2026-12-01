# WHY: Compare alternative algebraic weight-path summaries; no network behavior is used to tune them.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K1=W["conv1_w"]
dc=K1.sum((2,3))
gray=dc.sum(1)
energy=np.linalg.norm(K1.reshape(32,-1),axis=1)
results={}
for mode in ("signed","possum","poskernel","abs","poskernel_rownorm"):
    M={}
    for i in (2,3,5,6):
        K=W[f"conv{i}_w"]
        if mode in ("poskernel","poskernel_rownorm"): A=np.maximum(K,0).sum((2,3))
        elif mode=="abs": A=np.abs(K).sum((2,3))
        else: A=K.sum((2,3))
        if mode=="possum": A=np.maximum(A,0)
        if mode=="poskernel_rownorm": A=A/(A.sum(1,keepdims=True)+1e-15)
        M[i]=A
    K=W["conv4_w"]
    if mode in ("poskernel","poskernel_rownorm"): K=np.maximum(K,0)
    elif mode=="abs": K=np.abs(K)
    K=K.sum((2,3))
    if mode=="possum": K=np.maximum(K,0)
    M[4]=np.eye(96)
    for k in range(4): M[4][24*k:24*(k+1),24*k:24*(k+1)]+=K[24*k:24*(k+1)]
    if mode=="poskernel_rownorm": M[4]/=M[4].sum(1,keepdims=True)
    for gate in ("none","bias"):
        for center in (False,True):
            H=W["fc1_w"]
            if mode in ("possum","poskernel","poskernel_rownorm"): H=np.maximum(H,0)
            elif mode=="abs": H=abs(H)
            T=(W["fc2_w"]-W["fc2_w"].mean(0))@H
            for i in (6,5,4,3,2):
                if gate=="bias": T=T*expit(W[f"conv{i}_b"])[None,:]
                if center: T-=T.mean(1,keepdims=True)
                T=T@M[i]
                T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-15
            if center: T-=T.mean(1,keepdims=True)
            name=f"{mode}_{gate}_{center}"
            results[name]=T
            # Contrast summaries: sign indicates which member of each proposed pair is favored.
            Q=np.array([T[a]-T[b] for a,b in ((0,1),(3,7),(2,4),(5,6))])
            Q/=np.linalg.norm(Q,axis=1,keepdims=True)+1e-15
            metrics=np.column_stack((Q@gray,Q@(dc[:,0]-dc[:,2]),Q@energy))
            print(name,"pair contrasts [gray, red-blue, filter norm]\n",metrics)
np.savez("/work/path_variants.npz",**results)
