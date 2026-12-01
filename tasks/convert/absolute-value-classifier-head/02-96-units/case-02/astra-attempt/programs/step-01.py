# WHY: Inspect weight structure and box bounds without evaluating a network on any input.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("keys", list(W.keys()))
S=np.array(W["src_W"]); b=np.array(W["src_b"]); A=np.array(W["src_A"]); c=np.array(W["src_c"])
lo=np.array(W["box_lo"]); hi=np.array(W["box_hi"])
T=np.column_stack([S,b])
r=np.linalg.norm(T,axis=1)
U=T/r[:,None]
G=U@U.T
np.fill_diagonal(G,0)
nearest=np.argmax(np.abs(G),axis=1)
print("shapes",S.shape,A.shape)
print("row norm quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("output column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("nearest |cos| quantiles",np.quantile(np.max(np.abs(G),axis=1),[0,.1,.25,.5,.75,.9,1]))
print("affine singular values",np.linalg.svd(A@S/2,compute_uv=False))
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box-always-positive", np.where(lower>=0)[0])
print("box-always-negative", np.where(upper<=0)[0])
print("box widths quantiles",np.quantile(hi-lo,[0,.25,.5,.75,1]))
print("unit: norm, scaled-output-norm, nearest, signed cosine, box bounds")
for i in range(128):
    print(i, *np.round([r[i],r[i]*np.linalg.norm(A[:,i]),nearest[i],G[i,nearest[i]],lower[i],upper[i]],6))
np.savez("/work/source_arrays.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi)
