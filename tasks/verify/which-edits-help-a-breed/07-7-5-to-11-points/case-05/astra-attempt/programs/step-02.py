# WHY: Analyze edit directions and algebraic activation constraints from weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); q=np.asarray(W["fc1_b"])
cs=[16,19,14,17,15,12,0,2,11,13]
dead=(np.max(F,axis=1)<=0)&(q<=0)
print("Guaranteed-dead head units from g>=0:",np.flatnonzero(dead))
print("fc1 bias range",q.min(),q.max())
print("fc1 row-sum range",F.sum(1).min(),F.sum(1).max())
print("fc1 SVD",np.round(np.linalg.svd(F,compute_uv=False)[::8],4))
R=[]
labels=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        d=D[k]
        idx=np.argsort(abs(d))[-12:][::-1]
        print(f"\nedit {j} row {k} largest entries (index, delta, own weight, fc1 bias, fc1 row sum, fc1 row norm):")
        print(np.round(np.array([[i,d[i],A[k,i],q[i],F[i].sum(),np.linalg.norm(F[i])] for i in idx]),5))
        print("norm dF, dot bias, dot rownorm:",np.linalg.norm(d@F),d@q,d@np.linalg.norm(F,axis=1))
        print("alignment with all fc2 rows",np.round(A@d,4))
        print("positive / negative L1:",np.maximum(d,0).sum(),np.minimum(d,0).sum())
        R.append(d/np.linalg.norm(d)); labels.append((j,int(k)))
R=np.array(R)
print("\nDirection labels:",labels)
print("Direction correlations:\n",np.round(R@R.T,3))
np.savez("/work/weight_geometry.npz", directions=R, labels=np.array(labels))
