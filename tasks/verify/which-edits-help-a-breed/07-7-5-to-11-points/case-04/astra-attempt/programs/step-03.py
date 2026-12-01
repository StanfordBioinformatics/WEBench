# WHY: Analyze weight-derived alignments and head geometry without evaluating any input.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 biases:",b)
print("fc1 row norms:",np.linalg.norm(B,axis=1))
print("fc1 row sums:",B.sum(axis=1))
print("fc1 singular values:",np.linalg.svd(B,compute_uv=False))
print("edit cosine matrix", (D@D.T)/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
for j,c in enumerate(cs):
    d=D[j]; ix=np.argsort(abs(d))[-12:][::-1]
    print("\nEDIT",j,"target",c)
    print("top coordinates",ix,"values",d[ix])
    print("fc1 b there",b[ix],"fc1 rowsums",B[ix].sum(axis=1))
    print("dot all output rows",d@A.T)
    print("dot positive output rows",d@np.maximum(A,0).T)
    print("dot b1, positive b1, row norm, positive row sum",
          d@b,d@np.maximum(b,0),d@np.linalg.norm(B,axis=1),d@np.maximum(B,0).sum(axis=1))
    print("composed fc1 norm/min/max/sum",np.linalg.norm(d@B),(d@B).min(),(d@B).max(),(d@B).sum())
