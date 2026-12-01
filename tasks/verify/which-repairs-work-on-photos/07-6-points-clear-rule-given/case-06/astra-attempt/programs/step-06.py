# WHY: Recover rank-one edit mechanisms and exact row mixing from supplied weights only.
import numpy as np
np.set_printoptions(precision=7, suppress=True, linewidth=190)
Z=np.load("/work/weight_comparisons.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
print("Rank-one fc1 edits: fit D1 = -alpha*(A1 v)*v.T")
for j in [1,3,4,5,7,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]
    if v[:128].mean()<0: v=-v
    left=D1[j]@v
    a=A1@v
    alpha=-left@a/(a@a)
    rel=np.linalg.norm(left+alpha*a)/np.linalg.norm(left)
    print(j,"alpha",alpha,"relative residual",rel,
          "v weight mean",v[:128].mean(),"v centered norm",np.linalg.norm(v[:128]-v[:128].mean()),
          "v bias",v[128],"rank1 residual",np.linalg.norm(D1[j]-np.outer(left,v)))
    if j in [3,4]:
        print("v range",v[:128].min(),v[:128].max(),"left mean/std",left.mean(),left.std())
print("\nCandidate 2 minus scaled candidate 8 pair-row changes including biases")
for i,k in [(0,10),(4,9)]:
    r8=A2+D2[8]
    e=D2[2]-D2[8]
    pred=(13/54)*(r8[i]-r8[k])
    print(i,k,"residual on i",e[i]-pred,"residual on k",e[k]+pred)

print("\nfc2 weight row-identity cosine and own-to-best-other distance ratios")
for j in range(10):
    R=A2[:,:128]+D2[j,:,:128]
    S=A2[:,:128]
    R=R-R.mean(axis=1,keepdims=True)
    S=S-S.mean(axis=1,keepdims=True)
    sim=R@S.T/(np.linalg.norm(R,axis=1)[:,None]*np.linalg.norm(S,axis=1)[None,:])
    off=sim.copy()
    np.fill_diagonal(off,-np.inf)
    margin=np.diag(sim)-off.max(axis=1)
    print(j,"own cosine mean/min",np.diag(sim).mean(),np.diag(sim).min(),
          "identity margin mean/min",margin.mean(),margin.min())
