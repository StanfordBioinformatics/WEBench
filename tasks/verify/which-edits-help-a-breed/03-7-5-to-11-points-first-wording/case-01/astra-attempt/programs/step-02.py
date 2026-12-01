# WHY: Analyze head weights and ReLU sign constraints, without evaluating any network input.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
cs=[8,17,3,15,19,14,18,1,16,2]
dead=(A.max(axis=1)<=0)&(b<=0)
live=(A.min(axis=1)>=0)&(b>=0)
print("fc1 bias range",b.min(),b.max(),"dead",np.flatnonzero(dead),"always live",np.flatnonzero(live))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("unit, fc1 norm/min/max/sum/bias, fc2 colnorm, edit colnorm")
en=np.linalg.norm(D,axis=(0,1))
for k in np.argsort(en)[::-1]:
    print(k,*(np.round(v,6) for v in [np.linalg.norm(A[k]),A[k].min(),A[k].max(),A[k].sum(),b[k],np.linalg.norm(F[:,k]),en[k]]))
print("edit correlations")
T=np.stack([D[j,c] for j,c in enumerate(cs)])
print(np.round((T@T.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)),3))
print("fc1 positive fraction range",np.mean(A>0,axis=1).min(),np.mean(A>0,axis=1).max())
