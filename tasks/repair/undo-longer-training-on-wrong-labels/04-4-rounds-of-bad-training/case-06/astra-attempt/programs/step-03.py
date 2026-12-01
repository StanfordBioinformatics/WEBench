# WHY: Decompose weight-space offsets and shared directions; all quantities are products or decompositions of weights.
import numpy as np
d=np.load("/work/source_head.npz"); A=d["A"][:,:128]; B=d["B"][:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
G=[0,3,6,7,8,10]; H=[4,5,9,11]; T=[1,2]
u,s,v=np.linalg.svd(A,full_matrices=False)
for mode in ["raw","rowcenter","doublecenter"]:
    C=B.copy()
    if mode!="raw": C-=C.mean(1,keepdims=True)
    if mode=="doublecenter": C-=C.mean(0,keepdims=True)
    print("\nMODE",mode)
    print("row norms",np.linalg.norm(C,axis=1))
    print("singular values",np.linalg.svd(C,compute_uv=False))
    if mode=="doublecenter":
        print("row corr\n", np.corrcoef(C))
    R=C-C@u[:,:12]@u[:,:12].T
    p,t,q=np.linalg.svd(R,full_matrices=False)
    print("resid row norms",np.linalg.norm(R,axis=1))
    print("resid singular",t)
    print("top residual class loads\n",p[:,:3])
    print("top residual hidden vector correlations: A mean, B mean, missing mean, remaining mean")
    print(np.corrcoef(np.vstack((q[:3],A.mean(1),B.mean(0),B[G].mean(0),B[H+T].mean(0))))[:3,3:])
C=B-B.mean(0,keepdims=True)
P=np.eye(128)-np.ones((128,128))/128
Ac=P@A
u,s,v=np.linalg.svd(Ac,full_matrices=False)
R=C@P
print("\nA centered-hidden eigenvalues",s[:16])
print("B centered in centered-A top12 norm",np.linalg.norm(R@u[:,:12],axis=1))
print("B centered outside centered-A top12 norm",np.linalg.norm(R-R@u[:,:12]@u[:,:12].T,axis=1))
for grp in ([0,1,3,6],[2,7,8,10],H,G,T):
    C=B[grp]-B[grp].mean(0,keepdims=True)
    print("group",grp,"centered pair Gram\n",C@C.T)
    print("group center mean,std,norm",B[grp].mean(),B[grp].mean(0).std(),np.linalg.norm(B[grp].mean(0)))
