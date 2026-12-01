# WHY: Inspect weight structure and domain bounds for an algebraic ReLU-to-absolute-value conversion.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
Z=np.column_stack([S,b])
zn=np.linalg.norm(Z,axis=1)
U=Z/zn[:,None]
G=U@U.T
np.fill_diagonal(G,0)
best=np.argmax(np.abs(G),axis=1)
low=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("keys", list(W.keys()))
for name,x in [("row_norm_W",np.linalg.norm(S,axis=1)),("b",b),
               ("col_norm_A",np.linalg.norm(A,axis=0)),("box_lo",lo),("box_hi",hi),
               ("closest_abs_cosine",np.abs(G[np.arange(128),best]))]:
    print(name, "quantiles", np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("stable positive",np.where(low>=0)[0].tolist())
print("stable negative",np.where(high<=0)[0].tolist())
print("singular values augmented W", np.linalg.svd(Z,compute_uv=False))
pairs=sorted([(abs(G[i,j]),i,j,G[i,j]) for i in range(128) for j in range(i)],reverse=True)
print("closest pairs",pairs[:65])
print("A singular values",np.linalg.svd(A,compute_uv=False))
np.savez("/work/inspection.npz",Z=Z,unit_rows=U,norms=zn,lower=low,upper=high)
