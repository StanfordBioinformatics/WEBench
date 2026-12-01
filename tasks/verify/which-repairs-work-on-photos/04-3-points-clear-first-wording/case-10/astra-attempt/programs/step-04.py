# WHY: Analyze scaling, weight-space projections, and low-rank factors to identify repair mechanisms.
import numpy as np
from fractions import Fraction
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for i,j in [(0,8),(3,4),(2,8)]:
    for name,D in [("A",D1),("B",D2)]:
        r=np.vdot(D[i],D[j])/np.vdot(D[i],D[i])
        print(i,j,name,"scale",r,"fraction",Fraction(float(r)).limit_denominator(2000),"residual",np.linalg.norm(D[j]-r*D[i]))
print("A norm weight/bias:",np.linalg.norm(A[:,:-1]),np.linalg.norm(A[:,-1]))
print("A weight row sums range/quantiles",np.quantile(A[:,:-1].sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("A bias range/quantiles",np.quantile(A[:,-1],[0,.1,.25,.5,.75,.9,1]))
for j in [0,1,2,3,7,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("\nj",j,"A cos to -source",np.vdot(-A,D1[j])/np.linalg.norm(A)/np.linalg.norm(D1[j]))
    print("top 3 left row means:",np.mean(u[:,:3],axis=0),"right row means",np.mean(vt[:3,:-1],axis=1),"right bias",vt[:3,-1])
    for k in range(min(3,np.count_nonzero(s>1e-6))):
        v=vt[k];w=u[:,k]
        print("component",k,"singular",s[k],"right quantiles",np.quantile(v,[0,.1,.5,.9,1]),
              "left quantiles",np.quantile(w,[0,.1,.5,.9,1]))
        print("alignment u with A*v",np.dot(w,A@v)/(np.linalg.norm(A@v)+1e-15),
              "alignment v with A.T*u",np.dot(v,A.T@w)/(np.linalg.norm(A.T@w)+1e-15))
print("\nB row sums source",B[:,:-1].sum(axis=1))
for j in range(10):
    print(j,"B row sums",(B+D2[j])[:,:-1].sum(axis=1))
print("Mislabel matrix:\n",W["mislabel_matrix"])
