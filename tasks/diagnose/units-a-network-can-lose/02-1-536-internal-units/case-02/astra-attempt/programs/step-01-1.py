# WHY: Inspect the supplied weights and compute exact-form interval bounds over the full box.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min",a.min(),"max",a.max(),"nonzero",np.count_nonzero(a))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
A=W["W1"]; b=W["b1"]; lo=W["lo"]; hi=W["hi"]
L=b+np.maximum(A,0)@lo+np.minimum(A,0)@hi
U=b+np.maximum(A,0)@hi+np.minimum(A,0)@lo
print("lo",lo,"hi",hi)
print("h1 affine bounds: dead",np.sum(U<=0),"always nonnegative",np.sum(L>=0),"crossing",np.sum((L<0)&(U>0)))
print("W1 nnz per row",np.unique(np.count_nonzero(A,axis=1),return_counts=True))
print("W2 nnz per row",np.unique(np.count_nonzero(W["W2"],axis=1),return_counts=True))
print("W2 nnz per col",np.unique(np.count_nonzero(W["W2"],axis=0),return_counts=True))
print("W3 values",np.unique(W["W3"],return_counts=True))
np.savez("/work/bounds1.npz",L=L,U=U)
