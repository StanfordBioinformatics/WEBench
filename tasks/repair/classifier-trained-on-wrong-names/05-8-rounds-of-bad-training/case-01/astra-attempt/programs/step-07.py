# WHY: Quantify rank-one incoming-weight corrections and their overlap with preserved breed-contrast weights.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]; R=B[:,:128]
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
lost=[0,2,4,5,6,7,8,9,11]; kept=[1,3,10]
d=R[kept].mean(0)-R[lost].mean(0)
c=R[kept].mean(0); m=-R.mean(0)
v=np.ones(128)/np.sqrt(128); r=A[:,:128]@v
# Directions for the six within-source contrasts and two group contrasts.
rows=[]
for g in groups:
    rows.extend(R[g[:-1]]-R[g[:-1]].mean(0))
M=np.array([R[g].mean(0) for g in groups]); rows.extend(M-M.mean(0))
_,s,vh=np.linalg.svd(np.asarray(rows),full_matrices=False)
Q=vh[s>1e-8].T
dp=d-Q@(Q.T@d)
print("preserved semantic span rank",Q.shape[1])
print("incoming common-direction norm",np.linalg.norm(r),"mean",r.mean())
for name,u in [("d",d),("centered_d",d-d.mean()),("kept_mean",c),
               ("d_semantic_residual",dp)]:
    u=u/np.linalg.norm(u)
    delta=-np.outer(u*(u@r),v)
    Ar=A[:,:128]+delta
    print(name)
    print("unit direction mean",u.mean(),"edit norm",np.linalg.norm(delta))
    print("remaining common norm",np.linalg.norm(Ar@v),
          "row-sum quantiles",np.round(np.quantile(Ar.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print("kept/source mean contrast products before and after",
          np.round([d@r,d@Ar@v],3))
    print("semantic span overlap",np.linalg.norm(Q.T@u))
    print("output effect direction",np.round(R@u,3))
print("source contrast mode alignment")
C=np.concatenate([R[g[:-1]]-R[g[:-1]].mean(0) for g in groups])
u,s,vh=np.linalg.svd(C,full_matrices=False)
for i in range(6):
    z=vh[i]
    print(i,"B singular",s[i],"incoming norm",np.linalg.norm(z@A),"incoming common",z@r)
