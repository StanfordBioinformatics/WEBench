# WHY: Measure weight-Gram alignment across the frozen-trunk/head boundary, which could distinguish older structure from a recent head-only shift.
import numpy as np
W=np.load("/work/weights.npz")
A=W["fc1_w"]; K=W["conv6_w"]; q=W["attn_q"]
n=128
P=np.eye(n)-np.ones((n,n))/n
B=A@P
GA=B.T@B
def center(G):return P@G@P
def offvec(G):
    return G[np.triu_indices(n,1)]
np.set_printoptions(precision=5,suppress=True)
GAs=offvec(GA)
for name,F in [
    ("full kernels",K.reshape(n,-1)),
    ("kernel spatial sums",K.sum(axis=(2,3))),
    ("full normalized kernels",K.reshape(n,-1)/np.linalg.norm(K.reshape(n,-1),axis=1)[:,None]),
    ("normalized spatial sums",K.sum(axis=(2,3))/np.linalg.norm(K.sum(axis=(2,3)),axis=1)[:,None]),
]:
    GK=F@F.T
    X=np.c_[np.ones(len(GAs)),offvec(center(GK))]
    co=np.linalg.lstsq(X,GAs,rcond=None)[0]
    cor=np.corrcoef(X[:,1],GAs)[0,1]
    residual=GAs-X@co
    print(name,"centered off-diagonal correlation",cor,"slope",co[1],"residual SD",residual.std())
    # Compare the common-mode cross terms of both Gram matrices.
    u=np.ones(n)/np.sqrt(n)
    a_cross=P@(A.T@A)@u
    k_cross=P@GK@u
    print(" common-mode cross correlation",np.corrcoef(a_cross,k_cross)[0,1],
          "norms",np.linalg.norm(a_cross),np.linalg.norm(k_cross))
print("Alignment of first-head-layer input-column summaries with frozen weight statistics:")
print("col-norm vs kernel-norm",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(K.reshape(n,-1),axis=1))[0,1])
print("col-norm vs attention weights",np.corrcoef(np.linalg.norm(A,axis=0),q)[0,1])
