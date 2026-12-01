# WHY: Compare head weight products and edit residuals; these are tensor-level diagnostics, not outputs or activations on inputs.
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
E1,E2=D1[4]/.6,D2[4]/.6
Ar,Br=A+E1,B+E2
C=np.eye(12)-np.ones((12,12))/12
def product(A,B):
    return B[:,:128]@A
Mref=C@product(Ar,Br)
Ms=C@product(A,B)
print("source/reference centered product distance",np.linalg.norm(Ms-Mref),"reference norm",np.linalg.norm(Mref))
for i in range(10):
    M=C@product(A+D1[i],B+D2[i])
    print(i,"centered product distance",np.linalg.norm(M-Mref),
          "relative",np.linalg.norm(M-Mref)/np.linalg.norm(Ms-Mref),
          "cosine",np.vdot(M,Mref)/(np.linalg.norm(M)*np.linalg.norm(Mref)))
for name,E,D,base in [("fc1",E1,D1[2]/.89,A),("fc2",E2,D2[2]/.89,B)]:
    X=np.column_stack([E.ravel(),base.ravel()])
    coef=np.linalg.lstsq(X,D.ravel(),rcond=None)[0]
    R=D-(coef[0]*E+coef[1]*base)
    print("\n",name,"cand2 base vs reference edit/source",coef)
    print("residual norm",np.linalg.norm(R),"mean/std/skew/kurtosis",
          R.mean(),R.std(),np.mean(((R-R.mean())/R.std())**3),kurtosis(R.ravel()))
    print("residual singulars",np.linalg.svd(R,compute_uv=False)[:20])
    print("residual row mean std",np.std(R.mean(axis=1)),
          "col mean std",np.std(R.mean(axis=0)))
for i in [0,2,4,5,7,8]:
    u,s,v=np.linalg.svd(D1[i],full_matrices=False)
    print("\ncand",i,"top direction weight alignments")
    print("u vs fc2 rows", (B[:,:128]@u[:,0])/np.linalg.norm(B[:,:128],axis=1))
    print("u vs ref fc2 rows",(Br[:,:128]@u[:,0])/np.linalg.norm(Br[:,:128],axis=1))
    print("right dir vs mean source/ref fc1",
          np.dot(v[0],A.mean(axis=0))/np.linalg.norm(A.mean(axis=0)),
          np.dot(v[0],Ar.mean(axis=0))/np.linalg.norm(Ar.mean(axis=0)))
