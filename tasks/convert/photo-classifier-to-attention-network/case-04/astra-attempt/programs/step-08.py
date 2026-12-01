# WHY: Form centered Gaussian-Hermite correction coefficients from weight
# products and the already weight-derived covariance. No examples are generated
# or evaluated, and no behavior-matching objective is used.
import numpy as np, scipy.linalg as la, time
from scipy.special import ndtr
st=time.time()
cv=np.load("/work/covariances.npz")
patch=np.load("/work/patch_design.npz")
pd={k:np.array(v) for k,v in np.load("/work/prefix_design.npz").items()}
Wm=np.load("/work/prefix_weight_target.npy")
N=pd["S"].shape[1]
# Covariance of the three-site quadrature, represented as an interpolation
# operator on the source first-layer stationary covariance coefficients.
points={}
for yy,xx in patch["sites"]/2:
    y0=int(np.floor(yy)); x0=int(np.floor(xx))
    for y,wy in ((y0,1-(yy-y0)),(y0+1,yy-y0)):
     for x,wx in ((x0,1-(xx-x0)),(x0+1,xx-x0)):
      if wy*wx: points[(y,x)]=points.get((y,x),0)+wy*wx/3
C1=cv["cov1"]
Cs=np.zeros((8,8,32,32))
for y in range(8):
 for x in range(8):
  for (ay,ax),wa in points.items():
   for (by,bx),wb in points.items():
    Cs[y,x]+=wa*wb*C1[:,:,(4*y+ay-by)%32,(4*x+ax-bx)%32]
e,Q=np.linalg.eigh(Cs[0,0]); e=np.maximum(e,1e-8)
Linv=(Q/np.sqrt(e))@Q.T
transform=patch["R"]@Linv
Cs=np.einsum("ac,yxcd,bd->yxab",transform,Cs,transform)
pos=np.array([(y,x) for y in range(8) for x in range(8)])
diff=(pos[:,None]-pos[None,:])%8
Cov=Cs[diff[:,:,0],diff[:,:,1]].transpose(0,2,1,3).reshape(2048,2048)
Cov=(Cov+Cov.T)/2
# Recover unweighted coefficient tensors, not activations.
T=Wm.reshape(64,64,N+7,32).transpose(2,0,1,3)
T=np.einsum("npqc,cd->npqd",T,patch["Ri"])/pd["unit_weight"][:,None,None,None]
A=T[:N].reshape(N,64,2048)
flat=A.reshape(-1,2048)
variance=np.einsum("ij,ij->i",flat@Cov,flat).reshape(N,64)
sigma=np.sqrt(np.maximum(variance,1e-12))
mu=pd["biasconst"][:,None]+pd["biaspos"]@pd["Z"][:,1:].T
ratio=mu/sigma
slope=ndtr(ratio)
means=sigma*np.exp(-.5*ratio*ratio)/np.sqrt(2*np.pi)+mu*slope
# Restore the old subtracted linear coefficient, then subtract the new
# position-dependent first Hermite coefficient.
linear=T[N:]+np.einsum("oj,j,jpqc->opqc",pd["S"],pd["d"],T[:N])
linear-=np.einsum("oj,jp,jpqc->opqc",pd["S"],slope,T[:N])
T[N:]=linear
pd["m_original"]=pd["m"].copy()
pd["d_original"]=pd["d"].copy()
pd["m"]=means.mean(1)
pd["d_position"]=slope
pd["proxy_sigma"]=sigma
for l in (2,3,5):
    inds=np.flatnonzero(pd["selected"][:,0]==l)
    print("layer",l,"coefficient sigma",np.round([sigma[inds].min(),sigma[inds].mean(),sigma[inds].max()],3),
          "old/new correction centering",np.round([pd["m_original"][inds].mean(),pd["m"][inds].mean()],3))
new=np.einsum("npqc,cd->npqd",T,patch["R"])*pd["unit_weight"][:,None,None,None]
new=new.transpose(1,2,0,3).reshape(4096,-1)
np.save("/work/prefix_weight_target.npy",new)
np.savez("/work/prefix_design.npz",**pd)
np.savez("/work/coarse_covariance.npz",Cs=Cs)
print("coefficient compilation seconds",round(time.time()-st,2))
