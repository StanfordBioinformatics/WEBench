# WHY: Compute an analytic affine camera inverse from bounded beta-distribution
# moments, and project blur-inverse kernels using the weight-derived prior.
import numpy as np
from scipy.special import hyp2f1
from scipy.linalg import solve
z=np.load("/work/original.npz"); p=np.load("/work/weight_prior.npz")
M=z["cam_gain"][0]*z["cam_mix"]; gam=z["cam_gamma"]
mu=p["mean"]; C=p["color_cov"]
r=M.sum(1); m=M@mu
var=np.diag(M@(C*float(p["blurvar"]))@M.T)
q=(m+2*r)/(4*r)
vt=var/(4*r)**2
strength=q*(1-q)/vt-1
alpha=q*strength; beta=(1-q)*strength
def power_moment(power, shift_alpha=0):
    result=(1+r)**power*hyp2f1(-power,beta,alpha+beta+shift_alpha,2*r/(1+r))
    if shift_alpha:
        result*=alpha/(alpha+beta)
    return result
A0=power_moment(gam); A1=power_moment(gam,1)
Ey=2*(A0-1)
cross=8*r*(A1-q*A0)
slope=var/cross
offset=m-slope*Ey
# This is inversion of the first-degree orthogonal-polynomial truncation
# of the camera equation; no network examples are involved.
A=np.linalg.solve(M,np.diag(slope))
d=np.linalg.solve(M,offset)
print("camera pre-response mean",m,"variance",var)
print("bounded prior alpha,beta",alpha,beta)
print("inverse gamma slopes",slope,"intercepts",offset)
print("combined inverse matrix",A,"combined offset",d,sep="\n")
print("standardized camera prior mean",Ey)
G,H,Q=p["G"],p["H"],p["Q"]; D=p["D"]
K=z["conv1_w"].reshape(32,3,15)
def bilinear(X,T,Y):
    return np.einsum("bci,cd,ij,bdj->b",X,C,T,Y)
target=bilinear(K,Q,K)
for label, constraints in (("DC",D[:1]),("all_border_DC",D)):
    T=solve(G,H,assume_a="pos")
    U=solve(G,constraints.T,assume_a="pos")
    T+=U@np.linalg.solve(constraints@U,constraints-constraints@T)
    L=K@T.T
    energy=bilinear(L,G,L); cross_k=bilinear(L,H,K)
    print(label,"relative tensor error",np.sqrt(np.sum(energy-2*cross_k+target)/target.sum()),
          "kernel gain",np.linalg.norm(L)/np.linalg.norm(K),
          "max border-mask change",np.max(np.abs((L-K)@D.T)))
    print("per-filter effective norm ratio",np.round(np.sqrt(energy/target),3))
    np.save("/work/prior_spatial_"+label+".npy",T)
np.savez("/work/photometric_inverse.npz",matrix=A,offset=d,gamma_slope=slope,
         gamma_offset=offset,mean_camera=Ey,alpha=alpha,beta=beta)
