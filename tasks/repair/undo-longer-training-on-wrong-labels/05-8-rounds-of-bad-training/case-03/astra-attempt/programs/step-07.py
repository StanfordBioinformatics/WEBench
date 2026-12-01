# WHY: Construct an analytic output drift correction and examine a label-map
# reversal direction using only supplied weights and Gram-matrix objectives.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]; M=W["mislabel_matrix"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
X=A-A.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
lam=.8
P=(u*(s*s/(s*s+lam)))@u.T
dr=(B[K].mean(0)-B[R].mean(0))@(np.eye(128)-P)
dt=(B[K].mean(0)-B[T].mean(0))@(np.eye(128)-P)
Br=B.copy(); Br[R]+=dr; Br[T]+=dt
br=b.copy(); br[R]+=dr.mean(); br[T]+=dt.mean()
print("drift R mean norm and range",dr.mean(),np.linalg.norm(dr),dr.min(),dr.max())
print("drift T mean norm and range",dt.mean(),np.linalg.norm(dt),dt.min(),dt.max())
print("corrected B row means",Br.mean(1))
print("corrected B row norms",np.linalg.norm(Br,axis=1))
Bc=Br-Br.mean(0)
print("corrected B centered cos",Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1)[:,None]
Gc=Cn@Cn.T
mask=~np.eye(128,dtype=bool)
D=Bc.T@(M.T-np.eye(12))@Bc@A
def stats(AA):
    G=AA.T@AA
    k=np.sum(G[mask]*Gc[mask])/np.sum(Gc[mask]**2)
    err=np.linalg.norm((G-k*Gc)[mask])
    corr=np.corrcoef(G[mask],Gc[mask])[0,1]
    return err,k,corr
print("initial gram",stats(A), "direction norm",np.linalg.norm(D),"relative dot",np.sum(D*A)/np.linalg.norm(D)/np.linalg.norm(A))
def obj(t):return stats(A-t*D)[0]
res=minimize_scalar(obj,bounds=(-1,1),method="bounded")
print("gram optimum",res.x, res.fun)
for t in [0,.025,.05,.1,.2,.3,.5,res.x]:
    Ac=A-t*D
    print("t",t,"gram",stats(Ac),"delta norm",t*np.linalg.norm(D),"top spectrum",np.linalg.svd(Ac,compute_uv=False)[:12])
# Also test the first-layer mean-shift reversal direction separately.
dleft=Bc.T@(M.T-np.eye(12))@np.ones(12)
Dmean=np.outer(dleft,np.ones(128))
res2=minimize_scalar(lambda t:stats(A-t*Dmean)[0],bounds=(-.1,.1),method="bounded")
print("mean direction norm",np.linalg.norm(Dmean),"optimum",res2.x,"stats",stats(A-res2.x*Dmean))
np.savez("/work/drift_design.npz",B=Br,b=br,dr=dr,dt=dt,D=D,Dmean=Dmean,P=P)
