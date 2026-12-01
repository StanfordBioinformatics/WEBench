# WHY: Compare weight-only metrics for pairwise merging; no inputs or activations are evaluated.
import numpy as np
z=np.load("/work/head_geometry.npz")
A,b,R,F,d=(z[k] for k in ["A","b","R","F","d"])
C=A-A.mean(axis=0)
G=C@C.T
print("centered norms:", np.round(np.sqrt(np.diag(G)),4))
print("output column mean range:", np.round([A.mean(axis=0).min(),A.mean(axis=0).max()],4))
print("output column norm range:",np.round(np.quantile(np.linalg.norm(C,axis=0),[0,.1,.25,.5,.75,.9,1]),4))
print("positive fraction each head row:", np.round((C>0).mean(axis=1),3))
print("row sums of fc1:", np.round(F.sum(axis=1),3))
print("fc1 and fc2 column strength correlation:",
      np.corrcoef(np.linalg.norm(F,axis=1), np.linalg.norm(C,axis=0))[0,1])
for name,K in [("Euclidean",np.eye(128)),("fc1_Gram",F@F.T),
               ("fc1_diagonal",np.diag(np.sum(F*F,axis=1)))]:
    gram=C@K@C.T
    print("\nmetric",name)
    for s,t in R:
        ids=[s,t]
        sub=gram[np.ix_(ids,ids)]
        coef=np.linalg.solve(sub,np.diag(sub))
        cosine=sub[0,1]/np.sqrt(sub[0,0]*sub[1,1])
        print((int(s),int(t)),"cosine",round(cosine,4),
              "self-score-preserving coefficients",np.round(coef,4),
              "merged norm/original mean norm",
              round(np.sqrt(coef@sub@coef)/np.sqrt(np.diag(sub)).mean(),4))
print("\ncentered Gram eigenvalues", np.round(np.linalg.eigvalsh(G),5))
print("head and fc1 Gram normalized alignment",
np.sum((C.T@C)*(F@F.T))/(np.linalg.norm(C.T@C)*np.linalg.norm(F@F.T)))
