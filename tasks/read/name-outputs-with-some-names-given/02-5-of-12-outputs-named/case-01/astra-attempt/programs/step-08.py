# WHY: Analyze explicit bias-scaled weight matrices; the scaling is a weight-only heuristic, not an activation estimate for an input.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
C=np.asarray(W["conv1_w"])
rgb=C.sum(axis=(2,3))
n1=np.sqrt((C*C).sum(axis=(1,2,3)))
prop=np.column_stack([rgb,np.sqrt(np.maximum(n1*n1-(rgb*rgb).sum(axis=1)/15,0))])
layers=[("fc1",W["fc1_w"],W["fc1_b"])]
for i in (6,5,4,3,2):
    K=np.asarray(W[f"conv{i}_w"])
    if i==4:
        Kfull=np.zeros((96,96,3,3))
        for g in range(4):
            Kfull[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)]
        K=Kfull
    layers.append((str(i),K,W[f"conv{i}_b"]))
out={}
for temp in (.5,1.,2.):
    for mode in ("signed","positive"):
        D=A.copy()
        for name,K,b in layers:
            n=np.sqrt((K*K).reshape(len(K),-1).sum(axis=1))
            scale=expit(np.asarray(b)/(temp*np.maximum(n,1e-20)))
            K=np.asarray(K)
            if mode=="positive": K=np.maximum(K,0)
            M=K.sum(axis=(2,3)) if K.ndim==4 else K
            if name=="4": M=M+np.eye(96)
            D=(D*scale)@M
            if mode=="positive": D-=D.mean(axis=1,keepdims=True)
        D*=expit(W["conv1_b"]/(temp*n1))
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        out[f"{mode}_{temp}"]=D
        print("\n",mode,temp,"RGB,texture:\n",D@prop)
        CC=D@D.T
        print("unknowns [1,2,3,4,5,6,10] vs anchors [0,7,8,9,11]:\n",CC[np.ix_([1,2,3,4,5,6,10],[0,7,8,9,11])])
np.savez("/work/bias_scaled_paths.npz",**out)
