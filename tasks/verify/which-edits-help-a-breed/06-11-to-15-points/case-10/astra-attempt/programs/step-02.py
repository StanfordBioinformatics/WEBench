# WHY: Compare edits with head-weight geometry, without evaluating any network.
import numpy as np
F = W["fc2_w"]; A=W["fc1_w"]; b=W["fc1_b"]
targets=[14,11,2,13,1,3,17,16,12,19]
U,s,Vt=np.linalg.svd(F,full_matrices=False)
P=Vt.T@Vt
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False)[::8],4))
print("fc2 column norms range",np.min(np.linalg.norm(F,axis=0)),np.max(np.linalg.norm(F,axis=0)))
rows=[]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[k]; rows.append(d)
        top=np.argsort(abs(d))[-10:][::-1]
        print("\nedit",j,"row",k,"rowspace norm fraction",np.linalg.norm(d@P)/np.linalg.norm(d))
        print("alignment with all output rows",np.round(F@d,4))
        print("top dims: i, delta, fc1_b, fc1sum, fc1norm, fc2norm, target weight")
        for i in top:
            print(i, *np.round([d[i],b[i],A[i].sum(),np.linalg.norm(A[i]),np.linalg.norm(F[:,i]),F[c,i]],5))
        print("d@relu(fc1_b)", d@np.maximum(b,0))
        print("d@fc1 row positive norms",d@np.linalg.norm(np.maximum(A,0),axis=1))
R=np.array(rows)
print("\nEdit row singulars",np.linalg.svd(R,compute_uv=False))
print("Edit row correlations",np.round(R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)),3))
