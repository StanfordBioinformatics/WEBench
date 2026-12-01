# WHY: Find weight symmetries and likely sign-stable units using only weights, calibration mean/covariance, and box bounds.
import numpy as np
from scipy.spatial.distance import cdist
B=np.c_[W["src_W"],W["src_b"]]; A=W["src_A"]
X=W["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
n=np.linalg.norm(B,axis=1); U=B/n[:,None]
nw=np.linalg.norm(B[:,:128],axis=1); Uw=B[:,:128]/nw[:,None]
Dp=cdist(U,U); Dm=cdist(U,-U)
np.fill_diagonal(Dp,np.inf)
Dwp=cdist(Uw,Uw); Dwm=cdist(Uw,-Uw)
np.fill_diagonal(Dwp,np.inf)
m=B[:,:128]@mu+B[:,-1]
s=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",B[:,:128],cov,B[:,:128]),0))
print("opposite augmented pairs distance < .1")
for i,j in zip(*np.where(np.triu(Dm<.1,1))):
    print(i,j,Dm[i,j], "scaled output similarity", np.dot(A[:,i],A[:,j])/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])))
print("input-only pairs distance < .1")
for i in range(128):
    for j in range(i+1,128):
        if min(Dwp[i,j],Dwm[i,j])<.1:
            print(i,j,"same",Dwp[i,j],"opposite",Dwm[i,j],"bias/norm",B[i,-1]/nw[i],B[j,-1]/nw[j])
print("aggregate unit statistics: unit, bias/inputnorm, mean/sd, mean, sd, outputnorm*inputnorm")
for i in np.argsort(m/s):
    print(i,*["%.7g"%z for z in [B[i,-1]/nw[i],m[i]/s[i],m[i],s[i],np.linalg.norm(A[:,i])*nw[i]]])
print("covariance eigenvalue range",np.linalg.eigvalsh(cov)[[0,-1]])
np.savez("/work/moments.npz",mu=mu,cov=cov,m=m,s=s)
np.savez("/work/source_copy.npz",**{k:W[k] for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"]})
