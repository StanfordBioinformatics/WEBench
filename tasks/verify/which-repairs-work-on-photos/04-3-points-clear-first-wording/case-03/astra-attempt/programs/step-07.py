# WHY: Test exact affine relationships among weight edits and characterize class-group restoration, using weight-only least squares.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1;B2=A2+D2
for c in range(12):
    X=np.stack([A2[c],D2[4,c]],axis=1)
    ab=np.linalg.lstsq(X,D2[5,c],rcond=None)[0]
    print("row",c,"D5 ~= a*A2+b*D4",ab,"residual",np.linalg.norm(X@ab-D2[5,c]))
# Relationships within the leading edit subspaces (nothing is fitted to network behavior).
u,s,v=np.linalg.svd(D1[5],full_matrices=False)
R=v[:12].T@v[:12]
X=np.stack([(A1@R).ravel(),(D1[4]@R).ravel()],axis=1)
ab=np.linalg.lstsq(X,D1[5].ravel(),rcond=None)[0]
print("D1_5 subspace fit A1,D1_4",ab,"residual",np.linalg.norm(X@ab-D1[5].ravel()))
u4,s4,v4=np.linalg.svd(D1[4],full_matrices=False)
R4=v4[:12].T@v4[:12]
print("Unrepresented by D4 right subspace",np.linalg.norm(D1[5]@(np.eye(129)-R4)))
# Base for candidate 2 before its small output-row mixing.
C2=A2+D2[4]
C2[[4,5,7,9]]=A2[[4,5,7,9]]+(16/7)*D2[4,[4,5,7,9]]
mix=(A2+D2[2])@np.linalg.pinv(C2)
print("Candidate2 relative to full-strength small-group base\n",mix)
print("mapping residual",np.linalg.norm((A2+D2[2])-mix@C2))
# Singular strengths and source alignment for first-layer full-rank repairs.
for j in [4,5]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("Candidate",j,"edit singular strength/source projection")
    for k in range(12):
        print(k,s[k],u[:,k]@A1@v[k])
