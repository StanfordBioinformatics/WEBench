# WHY: Quantify low-rank, label-collapse-aligned structure using only head matrices.
import numpy as np
from scipy.stats import spearmanr
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=B-B.mean(0)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 top singular directions: singular value, right mean, left dot rowmean, projection onto output contrast span")
Q=np.linalg.svd(C.T,full_matrices=False)[0][:,:11]
for k in range(16):
    print(k,s[k],v[k].mean(),u[:,k]@A.mean(1),np.linalg.norm(Q.T@u[:,k]))
r=A.mean(1)
D=np.stack([B[10]-B[[4,7,8]].mean(0),B[11]-B[[2,3,9]].mean(0)],axis=1)
X=np.column_stack([np.ones(128),D])
co=np.linalg.lstsq(X,r,rcond=None)[0]
pred=X@co
print("rowmean regression on collapse directions",co,"std r/pred/resid",r.std(),pred.std(),(r-pred).std())
print("bias regression",np.linalg.lstsq(X,b,rcond=None)[0])
print("corr collapse dirs",np.corrcoef(D.T))
coef=np.linalg.lstsq(np.column_stack([np.ones(128),C.T]),r,rcond=None)[0]
print("full output-contrast coefficients for rowmean",coef)
print("rowmean unexplained std",np.std(r-np.column_stack([np.ones(128),C.T])@coef))
print("fc2 singular basis colmean correlations",np.corrcoef(np.vstack([B.mean(0),r,A.std(1),B.std(0),b])))
print("rowmean and output-contrast summaries by rowmean quartile")
for inds in np.array_split(np.argsort(r),4):
    print("n",len(inds),"rowmeans",np.mean(r[inds]), "B means",B[:,inds].mean(1),
          "B std",B[:,inds].std(1),"bias mean",b[inds].mean())
print("collapse regression on each fc1 column: mean/std/min/max",
      np.linalg.lstsq(X,A,rcond=None)[0].mean(1),
      np.linalg.lstsq(X,A,rcond=None)[0].std(1),
      np.linalg.lstsq(X,A,rcond=None)[0].min(1),
      np.linalg.lstsq(X,A,rcond=None)[0].max(1))
print("projection fc1 rowmean by B row", C@r)
print("fc2 bias",c)
