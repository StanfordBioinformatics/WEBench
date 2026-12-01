# WHY: Compare weight tensors, including antipodal directions and covariance-weighted geometry.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/analysis.npz")
S,b,A = W["src_W"],W["src_b"],W["src_A"]
U,r,T=D["U"],D["r"],D["T"]
mu,cov=D["mu"],D["cov"]
ad=cdist(U,-U)
np.fill_diagonal(ad,np.inf)
print("ANTIPODAL near pairs:")
for i,j in zip(*np.where(np.triu(ad<0.45,1))):
    ai,aj=A[:,i]*r[i],A[:,j]*r[j]
    print(i,j,"dist",ad[i,j],"Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
ev,Q=np.linalg.eigh(cov)
print("cov eigenvalue quantiles",np.percentile(ev,[0,10,25,50,75,90,100]))
R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
Z=np.column_stack((S@R,S@mu+b))
rn=np.linalg.norm(Z,axis=1)
Zn=Z/rn[:,None]
dp=cdist(Zn,Zn); dn=cdist(Zn,-Zn)
np.fill_diagonal(dp,np.inf); np.fill_diagonal(dn,np.inf)
print("DATA-METRIC pairs distance < .15:")
for i,j in zip(*np.where(np.triu(np.minimum(dp,dn)<.15,1))):
    ai,aj=A[:,i]*rn[i],A[:,j]*rn[j]
    print(i,j,"sign",1 if dp[i,j]<dn[i,j] else -1,
          "dist",min(dp[i,j],dn[i,j]),
          "Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
print("source output svd",np.linalg.svd(A,compute_uv=False))
print("same-direction close pairs:")
for i,j in zip(*np.where(np.triu(D["dist"]<.03,1))):
    ai,aj=A[:,i]*r[i],A[:,j]*r[j]
    print(i,j,"dist",D["dist"][i,j],"Acos",ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),
          "scaledAnorms",np.linalg.norm(ai),np.linalg.norm(aj))
np.savez("/work/geometry.npz",R=R,Z=Z,rn=rn,dp=dp,dn=dn)
