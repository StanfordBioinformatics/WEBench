# WHY: Refine the analytic coupled inverse with its affine offset and a nonnegative broad-suppression constraint, using parameter moments only.
import numpy as np
from scipy.optimize import brentq
np.set_printoptions(precision=6,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]
p=np.load("/work/coupled_moments.npz");d=p["d"];m=p["m"]
c=float(p["cosh"]);a=float(p["acoef"]);b=float(p["bcoef"])
d0=c*((d-d.mean())-b*(m-m.mean()))
r_raw=d-d0
shift=brentq(lambda t:np.maximum(r_raw-t,0).mean()-d.mean(),-1.,1.)
r=np.maximum(r_raw-shift,0)
d1=d-r
cov=lambda x,y:np.mean((x-x.mean())*(y-y.mean()))
k=cov(m,d1)/(cov(d,d1)+cov(d1,d1))
u=-k*(d+d1)
m1=m+u
beta_raw=cov(A[:,-1],d)/cov(m,d)
beta_decor=cov(A[:,-1],d1)/cov(m,d1)
print("projection shift, zero corrections",shift,(r==0).sum())
print("k: covariance-refined / hyperbolic",k,c*a/(c+1))
print("bias correction scale: raw / decorrelation",beta_raw,beta_decor)
print("d0 prior vs refined sd",d0.std(),d1.std())
print("recovered m mean/sd",m1.mean(),m1.std(),"d1 mean/sd",d1.mean(),d1.std(),"corr",np.corrcoef(m1,d1)[0,1])
for beta in [beta_raw,beta_decor]:
    bb=A[:,-1]+beta*u
    print("bias beta",beta,"mean/sd/corr_d1",bb.mean(),bb.std(),np.corrcoef(bb,d1)[0,1])
# Use the directly estimated per-coordinate update ratio, rather than forcing away all bias correlation.
beta=beta_raw
v=np.r_[np.ones(128),beta]
A1=A+np.outer(u,v)
t=np.full(12,-.25);t[[0,1,10]]=.75
db=B[[0,1,10],-1].mean()-B[[2,3,4,5,6,7,8,9,11],-1].mean()
B1=B-np.outer(t,np.r_[r,db])
U1=np.zeros((128,12));V1=np.zeros((129,12))
U1[:,0]=u;V1[:,0]=v
np.savez("/work/affine_coupled.npz",U1=U1,V1=V1,U2=np.eye(12),V2=(B1-B).T.copy())
np.savez("/work/affine_head.npz",A=A1,B=B1,u=u,v=v,r=r,d1=d1,k=k)
print("delta norms",np.linalg.norm(A1-A),np.linalg.norm(B1-B))
print("A1 top spectra",np.linalg.svd(A1,compute_uv=False)[:12])
print("A1 rowmean quantiles",np.quantile(m1,[0,.1,.25,.5,.75,.9,1]))
print("B1 rowmeans",B1[:,:128].mean(1))
print("B1 centered rownorms",np.linalg.norm(B1[:,:128]-B1[:,:128].mean(0),axis=1))
