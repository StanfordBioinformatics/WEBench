# WHY: Estimate coarse-group contamination from weight covariances, not outputs or examples.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc1_w"]; B=w["fc2_w"]; b=w["fc2_b"]
D=np.array([0,2,3,4,5,6,7,9,10]); T=np.array([1,8,11])
groups=[[0,1,5,6],[4,7,8,10],[2,3,9,11]]
C=B.copy(); C[D]+=B[T].mean(0)-B[D].mean(0); C-=C.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U,s,V=np.linalg.svd(A,full_matrices=False)
Alearn=U[:,:8]*np.sqrt(np.maximum(s[:8]**2-1.1**2,0))
for name,K in [("B",np.eye(128)),("BA",A),("learned-BA",Alearn)]:
 F=C@K
 totals=np.zeros(2)
 print("\n",name)
 for g,j in zip(groups,T):
  k=[i for i in g if i!=j]
  X=F[k]; m=X.mean(0); Y=F[j]
  gram=X@X.T
  diag=np.trace(gram)/3
  off=(gram.sum()-np.trace(gram))/6
  p=Y@m; ms=m@m
  print(g,"diag, off, target-dot-mean, meansq",diag,off,p,ms,
        "expected projection",off/ms,"actual",p/ms,"mixing excess",(p-off)/ms)
  print(" D BA/weight norms",np.linalg.norm(X,axis=1),"T norm",np.linalg.norm(Y),
        "target remaining norm after unmix",np.linalg.norm(Y-((p-off)/ms)*m))
  totals += [p-off,ms]
 print("pooled excess coefficient",totals[0]/totals[1])
# Between-group target/removed projections; these give a second weight-only view of broadening.
Md=np.array([C[[i for i in g if i!=j]].mean(0) for g,j in zip(groups,T)])
for name,K in [("B",np.eye(128)),("BA",A)]:
 Z=Md@K; Y=C[T]@K
 print(name,"dest by removed-group centroid dot matrix\n",Y@Z.T)
 print(name,"removed-group centroid gram\n",Z@Z.T)
 print(name,"least-squares coefficient matrix from weight tensors\n",Y@np.linalg.pinv(Z))
