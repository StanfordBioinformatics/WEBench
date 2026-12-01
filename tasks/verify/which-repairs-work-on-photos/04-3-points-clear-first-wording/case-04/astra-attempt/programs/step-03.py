# WHY: Decompose rank-one edits and cross-candidate residuals to identify weight-space mechanisms.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weight_analysis.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
mu=np.r_[A[:,:128].mean(axis=1)]
for j in [0,1,2,4,7,8,9]:
    u,s,vt=np.linalg.svd(D[j],full_matrices=False)
    print("candidate",j,"sv1",s[0],"right bias",vt[0,-1],
          "right ones cosine",vt[0,:128].sum()/np.sqrt(128),
          "left meanweight cosine",u[:,0]@mu/np.linalg.norm(mu))
    print("right top",vt[0,:16],"left top",u[:16,0])
    print("bias change norm",np.linalg.norm(D[j,:,-1]))
    print("correction to fc1 common component",np.linalg.norm((A+D[j])[:,:128].mean(axis=1)))
for i,j,s in [(3,7,.8/.49),(0,5,1.7/.7),(2,6,.93/1.6),(1,9,1)]:
    print("pair",i,j,"fc1 scale",s, "residual sv",np.linalg.svd(D[i]-s*D[j],compute_uv=False)[:12])
    print("fc2 residual at same scale",np.linalg.norm(E[i]-s*E[j]),"by row",
          np.linalg.norm(E[i]-s*E[j],axis=1))
    print("fc2 bias residual", (E[i]-s*E[j])[:,-1])
print("fc2 residual 4-8 row norms",np.linalg.norm(E[4]-E[8],axis=1))
for g in groups:
    x=E[4,g]; y=E[8,g]
    print("group",g,"4/8 scale",np.sum(x*y)/np.sum(y*y),
          "scale residual",np.linalg.norm(x-y*np.sum(x*y)/np.sum(y*y)))
print("candidate1-v9 fc2 bias-corrected residual sv", np.linalg.svd((E[1]-E[9])[:,:128],compute_uv=False))
for j in [4,8]:
    X=B+E[j]
    T=X@np.linalg.pinv(B)
    print("fc2 candidate",j,"fit as row-transform: relative residual",np.linalg.norm(X-T@B)/np.linalg.norm(X))
    print(T)
# Compare within-family rank-one candidate fc1 changes against the common rank-one from candidate 1.
for j in [0,5,9]:
    t=np.sum(D[j]*D[1])/np.sum(D[1]**2)
    print("fc1 candidate",j,"scale along c1",t,"residual sv",
          np.linalg.svd(D[j]-t*D[1],compute_uv=False)[:12])
