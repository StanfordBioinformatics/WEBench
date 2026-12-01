# WHY: Analyze normalized positive-weight paths, removing total excitation as a confound; no network inputs are used.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
def normrows(X):
    return X/np.maximum(X.sum(1,keepdims=True),1e-30)
def cos(X):
    X=X-X.mean(0)
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
def convmat(i,p):
    T=np.maximum(np.array(W[f"conv{i}_w"]),0)**p
    M=T.sum((2,3))
    if i==4:
        R=np.eye(96)
        for g in range(4):
            R[g*24:(g+1)*24,g*24:(g+1)*24]+=M[g*24:(g+1)*24]
        M=R
    return normrows(M)
T=np.array(W["conv1_w"])
rgb=T.sum((2,3))
# Channel descriptors from filter tensors alone.
dc=np.linalg.norm(rgb,axis=1)
gray=T.sum(1)
norm=np.linalg.norm(T.reshape(32,-1),axis=1)
desc=np.column_stack([rgb/norm[:,None],dc/norm,
                     np.linalg.norm(gray.reshape(32,-1),axis=1)/norm,
                     np.linalg.norm(np.diff(gray,axis=1).reshape(32,-1),axis=1)/norm,
                     np.linalg.norm(np.diff(gray,axis=2).reshape(32,-1),axis=1)/norm])
out={}
for p in [0.5,1.,2.,4.]:
    X=normrows(np.maximum(np.array(W["fc2_w"]),0)**p)
    X=X@normrows(np.maximum(np.array(W["fc1_w"]),0)**p)
    for i in [6,5,4,3,2]:
        X=X@convmat(i,p)
        if i in [5,2]:
            print("\npower",p,"through conv",i,"\n",cos(X))
    X-=X.mean(0)
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    print("Descriptor [R,G,B,DC ratio,gray ratio,vertical ratio,horizontal ratio]\n",X@desc)
    out["p"+str(p)]=X
np.savez("/work/normalized_paths.npz",**out,descriptors=desc)
