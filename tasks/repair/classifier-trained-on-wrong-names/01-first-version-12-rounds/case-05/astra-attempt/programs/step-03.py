# WHY: Measure alignment of head singular directions, group contrasts, and common suppression directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
groups=[[0,7,10,5],[2,3,11,8],[1,4,9,6]]
d=np.array([g[:3] for g in groups]).ravel()
t=np.array([g[3] for g in groups])
D=B[d]; T=B[t]; dm=D.mean(0); tm=T.mean(0)
S=np.array([B[g[:3]].mean(0) for g in groups]); Sc=S-dm
Tc=T-tm
print("suppressed group mean gram\n",Sc@Sc.T)
print("target centered gram\n",Tc@Tc.T)
print("target/group mean cross\n",Tc@Sc.T)
print("target fit to group means\n",Tc@np.linalg.pinv(Sc))
K=(Tc@Sc.T)@np.linalg.pinv(Sc@Sc.T)
R=Tc-K@Sc
print("target regression residual norms",np.linalg.norm(R,axis=1))
print("within dead group centered norms",np.array([np.linalg.norm(B[g[:3]]-B[g[:3]].mean(0),axis=1) for g in groups]))
print("cross active residual vs dead within-group vectors\n",R@(D-np.repeat(S,3,axis=0)).T)
u,s,vh=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
C=B.copy(); C[d]-=dm; C[t]-=tm
print("first 15 fc1 singular values",s[:15])
print("fc1 right singular cos with all-ones",vh[:15]@one)
print("fc1 left singular cos with all-ones",u[:,:15].T@one)
print("fc1 left singular projection of suppression",u[:,:15].T@(tm-dm)/np.linalg.norm(tm-dm))
print("fc1 left singular projection of fc2 target mean",u[:,:15].T@tm/np.linalg.norm(tm))
print("corrected fc2 projected onto first 12 fc1 left singular\n", C@u[:,:12])
print("corrected fc2 row norms",np.linalg.norm(C,axis=1))
print("fc1 mean incoming feature direction", A.mean(0))
print("incoming direction dm @ fc1",dm@A)
print("composite C@A gram\n",(C@A)@(C@A).T)
print("weight-only cross-layer balancing: cosine similarity fc1 rows to corresponding fc2 columns")
Ga=A@A.T; Gb=C.T@C
off=~np.eye(128,dtype=bool)
print(np.corrcoef(Ga[off],Gb[off]))
for g in groups:
    F=B[g[:3]]-B[g[:3]].mean(0)
    print("group",g,"within contrasts alignment A amplification",np.linalg.norm(F@A,axis=1)/np.linalg.norm(F,axis=1))
