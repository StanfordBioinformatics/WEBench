# WHY: Compare class directions in several weight-derived geometries, without evaluating the network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"])
A=np.array(W["fc1_w"])
def cos(X):
    X=X-X.mean(axis=0)
    n=np.linalg.norm(X,axis=1)
    return (X@X.T)/np.outer(n,n)
for name,X in [
    ("fc2",F),
    ("fc2@fc1",F@A),
    ("fc2@positive(fc1)",F@np.maximum(A,0)),
    ("positive(fc2)@fc1",np.maximum(F,0)@A),
]:
    print(name, "\n",cos(X))
C={}
for i in range(1,7):
    K=np.array(W[f"conv{i}_w"])
    M=K.sum(axis=(2,3))
    if i==4:
        R=np.zeros((96,96))
        for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=R
    C[i]=M
D=(F-F.mean(0))@A
for i in [6,5,4,3,2,1]:
    if i==4:
        D=D@(np.eye(96)+C[4])
    else:
        D=D@C[i]
    print("pullback through",i, "row norms", np.linalg.norm(D,axis=1))
    print(cos(D))
    if i==1:
        print("RGB DC class directions\n",D)
print("fc2 singular values",np.linalg.svd(F-F.mean(0),compute_uv=False))
print("largest class connections (fc2)")
for u in range(8):
    inds=np.argsort(F[u])[-12:][::-1]
    print(u,list(zip(inds,F[u,inds])))
