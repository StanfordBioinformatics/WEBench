# WHY: Inspect supplied weights and compute affine interval bounds over the entire box.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a=W[k]
    print(k, a.shape, "min/max", a.min(), a.max(), "nonzero", np.count_nonzero(a))
np.savez("/work/weights.npz", **{k:W[k] for k in W})
A=W["W1"]; b=W["b1"]; lo=W["lo"]; hi=W["hi"]
l=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
u=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
print("box",lo,hi)
print("h1 inactive",np.flatnonzero(u<=0).tolist())
print("h1 always affine",np.flatnonzero(l>=0).tolist())
print("W1 row nnz histogram",np.unique(np.count_nonzero(A,axis=1),return_counts=True))
print("W2 row nnz histogram",np.unique(np.count_nonzero(W["W2"],axis=1),return_counts=True))
print("W2 col nnz histogram",np.unique(np.count_nonzero(W["W2"],axis=0),return_counts=True))
print("W3",W["W3"])
hl=np.maximum(l,0); hu=np.maximum(u,0); C=W["W2"]; d=W["b2"]
L=np.maximum(C,0)@hl+np.minimum(C,0)@hu+d
U=np.maximum(C,0)@hu+np.minimum(C,0)@hl+d
print("h2 interval inactive",np.flatnonzero(U<=0).tolist())
print("h2 interval always affine",np.flatnonzero(L>=0).tolist())
np.savez("/work/bounds0.npz",l1=l,u1=u,l2=L,u2=U)
