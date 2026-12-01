# WHY: Combine the blur operator and analytic gamma-curvature residual into a 45-dimensional camera-inverse metric.
# All targets are source weight tensors; no images, examples, logits, or hidden activations are computed.
import numpy as np
from scipy.linalg import solve, eigh
S=np.load("/work/source_arrays.npz")
D=np.load("/work/operator_design.npz")
CI=np.load("/work/colour_inverse.npz")
A=S["cam_gain"][0]*S["cam_mix"]
gam=S["cam_gamma"]
col=D["colour"]; beta=float(D["blur_var"])
sigz=A@CI["sigx"]@A.T
r=np.sqrt(3*np.diag(sigz))/2
def pm(ex):
    return ((1+r)**(ex+1)-(1-r)**(ex+1))/(2*r*(ex+1))
mq=pm(gam); vq=pm(2*gam)-mq**2
j=3*(pm(gam+1)-mq)/r**2
resvar=np.maximum(4*vq-j*j*np.diag(sigz),0)
cc=sigz/np.sqrt(np.outer(np.diag(sigz),np.diag(sigz)))
Ncol=np.sqrt(np.outer(resvar,resvar))*cc**2
n=64; idx=np.arange(n); centers=np.arange(0,n,2)
B=np.zeros((n,n))
for i in range(n):
    for off,tap in zip(range(-5,6),S["cam_blur"]):
        a=i+off
        if a<0: a=-a
        if a>=n: a=2*n-2-a
        B[i,a]+=tap
def patch(M,offs):
    ii=centers[:,None]+np.asarray(offs)[None,:]
    valid=(ii>=0)&(ii<n)
    ii=np.clip(ii,0,n-1)
    return np.mean(M[ii[:,:,None],ii[:,None,:]]*valid[:,:,None]*valid[:,None,:],axis=0)
RBs=[]
for scale in D["scales"]:
    R=np.exp(-.5*((idx[:,None]-idx[None,:])/scale)**2)
    RBs.append(B@R@B.T)
G2=np.zeros((15,15))
for X in RBs:
    for Y in RBs:
        XY=X*Y
        G2+=np.kron(patch(XY,[-1,0,1]),patch(XY,[-2,-1,0,1,2]))
G2/=len(RBs)**2*beta**2
F=np.diag(j)@A
Gcam=np.kron((4/3)*F@col@F.T,D["G"])+np.kron(Ncol,G2)
Hcam=np.kron((4/3)*F@col,D["H"])
Jsrc=np.kron((4/3)*col,D["J"])
K=S["conv1_w"].reshape(32,45)
L=solve(Gcam,Hcam@K.T,assume_a="pos").T
DC=np.kron(np.eye(3),np.ones((1,15)))
targetDC=K@DC.T@CI["matrix"]
Z=solve(Gcam,DC.T,assume_a="pos")
anchor=Z@np.linalg.inv(DC@Z)
L+=(targetDC-L@DC.T)@anchor.T
base=targetDC@anchor.T
res=L-base
Gs=K@Jsrc@K.T
Gb=base@Gcam@base.T
Rp=res@Gcam@res.T
Rs=(Gs-Gb+Gs.T-Gb.T)/2
print("camera metric condition",np.linalg.cond(Gcam))
print("source residual eigenvalue range",np.linalg.eigvalsh(Rs)[[0,-1]])
def powmat(X,p):
    v,U=eigh((X+X.T)/2)
    if v.min()<=0: raise ValueError(v[:5])
    return (U*v**p)@U.T
Ss=powmat(Rs,.5)
T=Ss@powmat(Ss@Rp@Ss,-.5)@Ss
Lg=base+T@res
print("joint normalization eigenvalues",np.linalg.eigvalsh(T)[[0,-1]])
print("DC constraint error",np.max(np.abs(Lg@DC.T-targetDC)))
def diag_metrics(name,X):
    XX=X@Gcam@X.T
    XK=X@Hcam@K.T
    print(name,
          "weight norm",float(np.linalg.norm(X)),
          "maxabs",float(np.max(np.abs(X))),
          "relative operator residual",float(np.sqrt(np.trace(Gs+XX-XK-XK.T)/np.trace(Gs))),
          "relative Gram difference",float(np.linalg.norm(XX-Gs)/np.linalg.norm(Gs)))
diag_metrics("projection",L)
diag_metrics("joint normalization",Lg)
Lold=np.einsum("icp,cd->idp",np.load("/work/gram_design.npz")["L"],CI["matrix"]).reshape(32,45)
diag_metrics("earlier blur-only joint normalization with affine camera inverse",Lold)
np.savez("/work/joint_camera_design.npz",projection=L,normalized=Lg,base=base,
         normalization=T,Gcam=Gcam,Hcam=Hcam,Jsrc=Jsrc,targetDC=targetDC,
         G2=G2,mean_t=CI["mean_t"],P=CI["matrix"])
