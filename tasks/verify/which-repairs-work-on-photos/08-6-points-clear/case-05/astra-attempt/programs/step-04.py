# WHY: Identify exact row rescalings and weight-space class imbalance; this uses only head tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/head_analysis.npz'); A,B,D1,D2=[z[k] for k in ['A','B','D1','D2']]
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
for a,b in [(4,9),(4,5),(4,8),(7,1)]:
    print("D2 row scalars",a,"->",b)
    for k in range(12):
        t=np.dot(D2[a,k,:-1],D2[b,k,:-1])/np.dot(D2[a,k,:-1],D2[a,k,:-1])
        e=D2[b,k]-t*D2[a,k]
        print(k,round(t,9),"weight residual",np.linalg.norm(e[:-1]),"bias residual",e[-1])
print("\nGroup contrasts: norm, DC alignment, fraction positive, bias")
for j in [-1]+list(range(10)):
    C=B if j==-1 else B+D2[j]
    print("candidate",j)
    for ids in groups:
        q=C[ids[0]]-C[ids[1:]].mean(axis=0)
        print(ids, np.linalg.norm(q[:-1]), q[:-1].sum()/(np.sqrt(128)*np.linalg.norm(q[:-1])),
              np.mean(q[:-1]>0),q[-1])
print("\nCross-layer norm-weighted final-row contrasts, centered across classes")
for j in [-1]+list(range(10)):
    P=A if j==-1 else A+D1[j]
    Q=B if j==-1 else B+D2[j]
    r=np.linalg.norm(P[:,:-1],axis=1)
    c=Q[:,:-1]@r
    c-=c.mean()
    print(j, np.round(c,3), "norm",np.linalg.norm(c))
print("\nCandidate first-layer principal left direction alignment to output-edit row space")
for j in range(10):
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print(j, "source B times edit's left directions:",np.round(B[:,:-1]@u[:,:2],3).T,
         "updated B:",np.round((B+D2[j])[:,:-1]@u[:,:2],3).T)
