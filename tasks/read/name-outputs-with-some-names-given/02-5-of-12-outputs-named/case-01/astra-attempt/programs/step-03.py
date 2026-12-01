# WHY: Compare signed, positive, and squared weight-path summaries and their associations with first-layer filter properties.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
Ks={}
for i in range(2,7):
    K=np.asarray(W[f"conv{i}_w"])
    if i==4:
        Kfull=np.zeros((96,96,3,3))
        for g in range(4):
            Kfull[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)]
        K=Kfull
    Ks[i]=K
C1=np.asarray(W["conv1_w"])
rgb=C1.sum(axis=(2,3))
lum=C1.sum(axis=1)
props=np.column_stack([rgb, np.linalg.norm(C1,axis=(1,2,3)) if False else np.sqrt((C1*C1).sum(axis=(1,2,3))),
    np.sqrt(((lum-lum.mean(axis=(1,2),keepdims=True))**2).sum(axis=(1,2))),
    np.sqrt(((C1-C1.mean(axis=(2,3),keepdims=True))**2).sum(axis=(1,2,3)))])
def cos(X):
    return X@X.T/np.maximum(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:],1e-30)
out={}
for mode in ("signed","positive","positive_normalized","square","signed_rownorm","positive_sum"):
    B=np.asarray(W["fc1_w"])
    if mode.startswith("positive"): B=np.maximum(B,0)
    if mode=="square": B=B*B
    if mode in ("positive_normalized","square","signed_rownorm"): B=B/np.maximum(np.abs(B).sum(axis=1,keepdims=True),1e-20)
    D=A@B
    for i in (6,5,4,3,2):
        K=Ks[i]
        if mode in ("positive","positive_normalized"): M=np.maximum(K,0).sum(axis=(2,3))
        elif mode=="positive_sum": M=np.maximum(K.sum(axis=(2,3)),0)
        elif mode=="square": M=(K*K).sum(axis=(2,3))
        else: M=K.sum(axis=(2,3))
        if i==4: M=M+np.eye(96)
        if mode in ("positive_normalized","square","signed_rownorm"): M=M/np.maximum(np.abs(M).sum(axis=1,keepdims=True),1e-20)
        D=D@M
        if mode.startswith("positive") or mode=="square":
            D-=D.mean(axis=1,keepdims=True)
    out[mode]=D
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print("\nMODE",mode)
    print("Conv1-filter property coefficients (R,G,B,norm,luminance texture,all texture):\n",D@props)
    print("Cosine:\n",cos(D))
np.savez("/work/path_summaries.npz",**out)
