# WHY: Test algebraic repair mechanisms and compare weight subspaces; all calculations use supplied tensors only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
ua,sa,va=np.linalg.svd(A,full_matrices=False)
print("source A singular values",sa[:25])
for j in [0,1,2,3,4,5,6,8]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    r=np.sum(s>1e-8)
    proj=u[:,:r]@(u[:,:r].T@A@v[:r].T)@v[:r]
    t=np.sum(proj*D1[j])/np.sum(D1[j]**2)
    print("fc1",j,"rank",r,"source projection factor",t,"residual",np.linalg.norm(proj-t*D1[j]),
          "source offdiagonal into edit",np.linalg.norm(u[:,:r].T@A@(np.eye(129)-v[:r].T@v[:r])),
          np.linalg.norm((np.eye(128)-u[:,:r]@u[:,:r].T)@A@v[:r].T))
    if j==1:
        print("source in edit bases",u[:,:12].T@A@v[:12].T)
for j in [1,6]:
    T=(ua[:,:12]*sa[:12])@va[:12]
    alpha=-np.sum(D1[j]*T)/np.sum(T*T)
    print(j,"source leading-SVD shrink scale",alpha,"residual",np.linalg.norm(D1[j]+alpha*T))
# Compare low-rank families after removing their leading singular component.
for j in [0,3,4,5]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("fc1",j,"edit left-space overlap with shared rank12",
          np.linalg.svd(u[:,:min(3,np.sum(s>1e-8))].T@np.linalg.svd(D1[1],full_matrices=False)[0][:,:12],compute_uv=False))
# Check whether differences between distinct repair families share a compact linear span.
M=np.stack([D1[j].ravel() for j in [0,1,2,3,4,5,6,7,8,9]])
print("fc1 edit-family singular values",np.linalg.svd(M,compute_uv=False))
print("fc2 class-centered head spectra")
P=np.eye(12)-np.ones((12,12))/12
for j in [-1]+list(range(10)):
    X=B if j==-1 else B+D2[j]
    print(j, np.linalg.svd(P@X,compute_uv=False)[:11])
