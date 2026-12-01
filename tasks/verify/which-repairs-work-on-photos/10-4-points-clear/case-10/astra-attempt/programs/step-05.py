# WHY: Recover exact algebraic relationships among edits and compare head coefficients to a rollback-derived reference.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
# Construct a weight reference by undoing the exact 0.65 edit scale.
H1=A+D1[3]/0.65
H2=B+D2[3]/0.65
print("reference head norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference biases",H2[:,-1])
print("reference fc2 row means",H2[:,:128].mean(axis=1))
for j in range(10):
    C,E=A+D1[j],B+D2[j]
    dc=C-H1; de=E-H2
    cE=E-E.mean(axis=0); cH=H2-H2.mean(axis=0)
    print(j,"reference distances",np.linalg.norm(dc),np.linalg.norm(de),
          "centered fc2 distance",np.linalg.norm(cE-cH),
          "centered fc2 cosine",np.vdot(cE,cH)/np.linalg.norm(cE)/np.linalg.norm(cH),
          "fc2 row cosines",np.sum(E*H2,axis=1)/np.linalg.norm(E,axis=1)/np.linalg.norm(H2,axis=1))
# Determine whether candidate 0 mixes rows of the full-strength variant of 4.
F=B+D2[4].copy()
F[groups[2]]=B[groups[2]]+D2[4,groups[2]]/0.525
E=B+D2[0]
M=E@np.linalg.pinv(F)
print("\n0 vs full-group 4 row-mixing matrix:\n",M)
print("row-mixing residuals",np.linalg.norm(E-M@F,axis=1))
# Candidate 1's possible row mixing of the source.
M1=(B+D2[1])[:,:128]@np.linalg.pinv(B[:,:128])
print("\n1 vs source row-mixing matrix:\n",M1)
print("weight residuals",np.linalg.norm((B+D2[1])[:,:128]-M1@B[:,:128],axis=1))
print("bias residuals",(B+D2[1])[:,-1]-M1@B[:,-1])
for j in [1,2,6]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    v=v[0]; u=u[:,0]
    av=A@v
    alpha=np.vdot(av,u*s[0])/np.vdot(av,av)
    print("\nD1",j,"right-projection coefficient",alpha,"residual",np.linalg.norm(u*s[0]-alpha*av),
          "v uniform cosine",v.sum()/np.sqrt(len(v)),"left mean",u.mean(),"right extrema",v.min(),v.max())
np.savez("/work/references.npz",H1=H1,H2=H2,F4=F,F5=(B+D2[5]))
