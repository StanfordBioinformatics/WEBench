# WHY: Analyze edit directions against supplied head weights and identify structurally inactive hidden units.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = W["fc2_w"]; B = W["fc1_w"]; b = W["fc1_b"]
cs = [14,11,2,13,1,3,17,16,12,19]
print("fc1 bias",b)
print("fc1 row norms",np.linalg.norm(B,axis=1))
dead = (B.max(axis=1)<=0)&(b<=0)
print("provably dead",np.flatnonzero(dead))
print("fc1 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 singular values",np.linalg.svd(A,compute_uv=False))
rows=[]
for j,c in enumerate(cs):
    D = W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; rows.append(d/np.linalg.norm(d))
        coef=np.linalg.lstsq(A.T,d,rcond=None)[0]
        corr = A@d/(np.linalg.norm(A,axis=1)*np.linalg.norm(d))
        ix=np.argsort(abs(d))[-12:][::-1]
        print("\nedit,row",j,r,"dead norm share",np.linalg.norm(d[dead])/np.linalg.norm(d))
        print("top coordinates",list(zip(ix,np.round(d[ix],4))))
        print("head correlations",corr)
        print("head span residual fraction", np.linalg.norm(d-coef@A)/np.linalg.norm(d),"coefficients",coef)
print("\nnormalized edit row Gram")
print(np.array(rows)@np.array(rows).T)
