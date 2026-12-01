# WHY: Construct weight-only path descriptors and relate them to first-layer filter color/texture statistics.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def mat(i, mode):
    T=np.array(W[f"conv{i}_w"])
    if mode=="positive":
        T=np.maximum(T,0)
    elif mode=="signed_square":
        T=T*np.abs(T)
    M=T.sum((2,3))
    if i==4:
        R=np.eye(96)
        for g in range(4):
            R[g*24:(g+1)*24,g*24:(g+1)*24]+=M[g*24:(g+1)*24]
        M=R
    return M
def cos(X):
    X=X-X.mean(0)
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
T=np.array(W["conv1_w"])
rgb=T.sum((2,3))
gray=T.sum(1)
features=np.column_stack([
    rgb,
    np.linalg.norm(T.reshape(32,-1),axis=1),
    np.linalg.norm(gray.reshape(32,-1),axis=1),
    np.linalg.norm(np.diff(gray,axis=1).reshape(32,-1),axis=1),
    np.linalg.norm(np.diff(gray,axis=2).reshape(32,-1),axis=1)])
print("First-layer descriptors [R,G,B, weight norm, gray norm, vertical variation, horizontal variation]")
print(np.column_stack([np.arange(32),features]))
saved={}
for mode in ["positive","signed_square"]:
    A=np.array(W["fc2_w"])
    F=np.array(W["fc1_w"])
    if mode=="positive":
        A=np.maximum(A,0)
        F=np.maximum(F,0)
        F/=F.sum(1,keepdims=True)
    else:
        F=F*np.abs(F)
    X=(A-A.mean(0))@F
    print("\n",mode,"through fc1 cosine\n",cos(X))
    for i in [6,5,4,3,2]:
        M=mat(i,mode)
        if mode=="positive":
            M/=M.sum(1,keepdims=True)
        X=X@M
        if i in [5,2]:
            print(mode,"through conv",i,"cosine\n",cos(X))
    saved[mode]=X
    Xn=X/np.linalg.norm(X,axis=1,keepdims=True)
    print("Descriptor projection [R,G,B,norm,gray norm,vertical,horizontal]\n",Xn@features)
    print("Highest/lowest first-layer channel coefficients")
    for u in range(8):
        ix=np.argsort(Xn[u])
        print(u, "high",list(zip(ix[-6:].tolist(),Xn[u,ix[-6:]].round(3).tolist())),
              "low",list(zip(ix[:6].tolist(),Xn[u,ix[:6]].round(3).tolist())))
np.savez("/work/weight_paths.npz",**saved,features=features)
