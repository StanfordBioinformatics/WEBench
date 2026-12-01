# WHY: Inspect weight-space offset sensitivity and initialization-scale estimates, without constructing or evaluating input examples.
import numpy as np
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
C=V-V.mean(axis=0)
K=C@C.T
y=-np.ones(20); y[[1,4,9,10,11,12,14,15,17,19]]=1
n2=np.diag(K); n2c=n2-n2.mean()
ones=np.ones(128)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("norm-square and row-sum correlation",np.corrcoef(n2,C.sum(axis=1))[0,1])
print("breed norm-square contrasts",y@n2/10)
print("raw group contrast coordinate sum",(y@C/10).sum())
for lam in [0.125,0.25,0.5,1.,2.,4.,20.,1e6]:
    c=np.linalg.solve(K+lam*np.eye(20),y)
    q=c@C
    n=np.linalg.norm(q)
    print("ridge",lam,"bias",c@b/n,"norm-square coefficient",c@n2/n,
          "cosine with raw",(q@(y@C))/(n*np.linalg.norm(y@C)),
          "fc1-alignment",(q@A@A.T@q)/(q@q))
# Identify low-head-variation columns solely to estimate the residual weight scale.
v=np.var(C,axis=0,ddof=1)
order=np.argsort(v)
print("lowest-variance head columns",order[:16])
print("their centered head std",np.sqrt(v[order[:16]]))
print("their fc1 row norms",np.linalg.norm(A[order[:16]],axis=1))
# Compare the target contrast to feature-uniform and fc1-row-sum directions.
q=y@C
for name,u in [("uniform",ones),("fc1 row sums",A.sum(axis=1)),
               ("head mean",V.mean(axis=0))]:
    print(name,"contrast cosine",q@u/np.linalg.norm(q)/np.linalg.norm(u))
