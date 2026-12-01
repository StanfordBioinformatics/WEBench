# WHY: Form weight-only path products and first-layer filter descriptors to interpret class directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=np.array(W["fc2_w"])
C=F-F.mean(0)
kernels={i:np.array(W[f"conv{i}_w"]) for i in range(1,7)}
M={i:k.sum((2,3)) for i,k in kernels.items()}
M4=np.zeros((96,96))
for g in range(4): M4[g*24:(g+1)*24,g*24:(g+1)*24]=M[4][g*24:(g+1)*24]
M[4]=M4+np.eye(96)
A=C@W["fc1_w"]
for label, X in [("head product",A),("conv6 product",A@M[6]),("conv5 product",A@M[6]@M[5])]:
    X=X-X.mean(0)
    cos=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    print(label,"cosine\n",cos)
P=A@M[6]@M[5]@M[4]@M[3]@M[2]
K=kernels[1]
dc=K.sum((2,3))
print("first layer [R,G,B sums] and norm")
print(np.c_[np.arange(32), dc, np.linalg.norm(K.reshape(32,-1),axis=1), W["conv1_b"]])
print("linear path RGB sums")
print(P@dc)
def normrows(X):
    return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
for method in ["signed","positive","mixed"]:
    R=C.copy()
    for B in [W["fc1_w"],M[6],M[5],M[4],M[3],M[2]]:
        if method=="signed":
            R=normrows(R)@normrows(B)
        elif method=="positive":
            R=normrows(np.maximum(R,0))@normrows(np.maximum(B,0))
        else:
            R=normrows(np.maximum(R,0))@normrows(B)
    R=R-R.mean(0)
    print(method,"RGB",R@dc)
    print(method,"top first-layer channels")
    for u in range(12):
        ix=np.argsort(R[u])
        print(u,"+",ix[-6:][::-1],"-",ix[:4])
np.savez("/work/path_products.npz", path=P, dc=dc)
