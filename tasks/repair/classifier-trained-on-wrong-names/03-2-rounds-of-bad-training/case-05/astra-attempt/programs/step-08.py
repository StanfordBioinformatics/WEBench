# WHY: Check the predicted sign pattern of group-specific parameter drift using weight-path Gram matrices.
import numpy as np
from scipy.linalg import null_space
orig=np.load("/work/original_head.npz"); A=orig["A"]; B=orig["B"]
rep=np.load("/work/common_repair_head.npz"); Ar=rep["A"]; Br=rep["B"]
z=np.load("/work/label_subspaces.npz"); G=z["G"]; D=z["D"]
groups=[[0,3,5,8],[2,1,4,10],[6,7,9,11]]
N=np.ones(129)/np.sqrt(129)
R=((G-G.mean(0))@B[:,:128])@A
R-=np.outer(R@N,N)
R/=np.linalg.norm(R,axis=1,keepdims=True)
X=D@Br[:,:128]
print("group input direction cosines\n",np.round(R@R.T,3))
print("repaired merge paths vs group directions\n",np.round((X@Ar)@R.T,4))
print("diagonal",np.diag((X@Ar)@R.T))
for k,g in enumerate(groups):
    L=np.zeros((2,12))
    L[:,g[1:]]=null_space(np.ones((1,3))).T
    Y=L@Br[:,:128]
    print("group",g,
          "merge norm/path",np.linalg.norm(X[k]),np.linalg.norm(X[k]@Ar),
          "lost contrast norms",np.linalg.norm(Y,axis=1),
          "lost path norms",np.linalg.norm(Y@Ar,axis=1),
          "own coarse projections",(Y@Ar)@R[k])
# Parameter-space estimate for an update of the form X.T @ R.
T=X.T@R
AQ=Ar@np.linalg.pinv(R)@R
coef=np.sum(Ar*T)/np.sum(T*T)
print("coarse update coefficient",coef,"edit norm",abs(coef)*np.linalg.norm(T))
print("cross Gram predicted by unit update\n",np.round((X@T)@R.T,4))
print("cross Gram after estimated update\n",np.round((X@(Ar-coef*T))@R.T,4))
np.savez("/work/coarse_drift_stats.npz",R=R,X=X,coefficient=coef)
