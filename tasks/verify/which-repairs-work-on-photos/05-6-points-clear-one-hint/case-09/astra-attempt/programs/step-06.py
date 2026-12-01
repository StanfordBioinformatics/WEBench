# WHY: Identify exact class-mixing edits and compare bias damage with classifier weight scales, using weights only.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
base=B+D2[6]/2.7
R=(B+D2[7])-base
print("Candidate 7 mixing relative to full-strength repair:")
for p,q in [(0,1),(2,4),(5,6)]:
    diff=base[q]-base[p]
    alpha=np.dot(R[p],diff)/np.dot(diff,diff)
    print((p,q),"mix fraction",alpha,
          "residual norm",np.linalg.norm(R[p]-alpha*diff),
          "pair residual sum norm",np.linalg.norm(R[p]+R[q]))
print("Candidate 2/4 bias differences",D2[4,:,128]-D2[2,:,128])
print("\nClassifier row-difference scales")
for j in [-1,2,5,7,8,9]:
    X=A if j==-1 else A+D1[j]
    Y=B if j==-1 else B+D2[j]
    weight_diffs=Y[:,None,:128]-Y[None,:,:128]
    norms=np.linalg.norm(weight_diffs,axis=2)
    mask=~np.eye(12,dtype=bool)
    print(j,"pairwise fc2 weight norm quantiles",
          np.quantile(norms[mask],[0,.25,.5,.75,1]),
          "bias range",np.ptp(Y[:,128]))
    # Matrix composition and projections are weight-space operations, not evaluations on inputs.
    L=Y[:,:128]@X[:,:128]
    L-=L.mean(axis=0,keepdims=True)
    lm=L.mean(axis=1)
    print("class-centered linear composition norm",np.linalg.norm(L),
          "constant-column part norm",np.linalg.norm(lm)*np.sqrt(128),
          "centered part norm",np.linalg.norm(L-lm[:,None]))
print("\nCandidate 9 fc2 edit-bias values",D2[9,:,128])
print("Candidate 5 fc2 edit-bias values",D2[5,:,128])
