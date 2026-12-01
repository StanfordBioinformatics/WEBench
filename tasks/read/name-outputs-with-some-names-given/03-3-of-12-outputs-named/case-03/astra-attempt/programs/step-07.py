# WHY: Trace sparse positive weight connections and summarize their first-layer filter properties.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
K=W["conv1_w"]
kn=np.linalg.norm(K.reshape(32,-1),axis=1)
rgb=K.sum(axis=(2,3))/kn[:,None]
warm=(rgb[:,0]-rgb[:,2])/np.sqrt(2)
bright=rgb.sum(axis=1)/np.sqrt(3)
color=np.linalg.norm(rgb,axis=1)/np.sqrt(15)
def sparse(A,k):
    A=np.maximum(A,0).copy()
    k=min(k,A.shape[1])
    ix=np.argpartition(A,-k,axis=1)[:,-k:]
    B=np.zeros_like(A)
    np.put_along_axis(B,ix,np.take_along_axis(A,ix,axis=1),axis=1)
    return B/np.maximum(B.sum(axis=1,keepdims=True),1e-12)
def cm(n,kind):
    K=W[f"conv{n}_w"]
    A=K.sum(axis=(2,3)) if kind=="dc" else np.maximum(K,0).sum(axis=(2,3))
    if n==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B+np.eye(96)
    return A
outs={}
for kind in ["dc","positive"]:
    for k in [2,4,8,16,32]:
        D=sparse(F,16)
        for A in [W["fc1_w"]]+[cm(n,kind) for n in [6,5,4,3,2]]:
            D=D@sparse(A,k)
        Dc=D-D.mean(axis=0)
        Dc/=np.maximum(np.linalg.norm(Dc,axis=1,keepdims=True),1e-12)
        outs[f"{kind}{k}"]=Dc
        print(kind,k,"unit: warmth, luminance, color-vs-edge")
        print(np.round(Dc@np.stack([warm,bright,color],axis=1),3))
np.savez("/work/sparse_paths.npz",**outs)
