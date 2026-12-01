# WHY: Measure weight-only geometry relevant to aggregating breed covectors into four classes.
import numpy as np
Z=np.load("/work/source_weights.npz")
A=Z["fc2_w"]; A=A-A.mean(0)
F=Z["fc1_w"]; b=Z["fc2_b"]
groups=[[3,4],[0,1,2,5],[10,11,12,13,14,16,18,19],[6,7,8,9,15,17]]
P=np.zeros((4,20))
for j,g in enumerate(groups): P[j,g]=1/len(g)
G=A@A.T
U,s,V=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 row sums",F.sum(1))
print("fc2 centered column norms",np.linalg.norm(A,axis=0))
print("group means Gram\n",P@G@P.T)
print("group average bias",P@b)
print("alignment of group mean covectors with breed covectors\n", P@G)
print("squared eigenvalues fc2",s*s)
print("group-contrast energy by eigenvector\n",np.square((P-P.mean(0))@U))
print("output bias norm",np.linalg.norm(b-b.mean()))
# Compare fc1 Gram restricted to the source-head span with its orthogonal complement.
H=F@F.T
V19=V[:19].T
print("fc1 Gram projected to output span eigenvalues",np.linalg.eigvalsh(V19.T@H@V19))
print("fc1 total Gram trace",np.trace(H))
print("fc1 Gram trace in output span",np.trace(V19.T@H@V19))
print("correlation of output-column squared norm with fc1-row squared norm",
      np.corrcoef(np.sum(A*A,axis=0),np.sum(F*F,axis=1))[0,1])
print("correlation of output-column mean with fc1 row sum",
      np.corrcoef(Z["fc2_w"].mean(0),F.sum(1))[0,1])
# Spectrum of weight differences between breeds sharing a target class.
R=A-np.stack([A[g].mean(0) for g in groups])[
    np.argmax(P>0,axis=0)]
print("within-target residual singular values",np.linalg.svd(R,compute_uv=False))
