# WHY: Construct kernel-level covariance/blur operators and an analytic radiometric inverse.
# All objectives use weights, camera equations, and the stated spectral model; no network is run.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import hyp2f1
d=np.load("/work/spectral_design.npz")
K=np.asarray(W["conv1_w"]).reshape(32,45)
mu=d["mean"]
rho=d["theta"][1]
Ccol=(1-rho)*np.eye(3)+rho*np.ones((3,3))
P=d["power"]
c=np.fft.ifft2(P).real
taps=np.asarray(W["cam_blur"])
# Finite-image spatial covariance and its exactly reflected blur transforms.
coords=np.indices((64,64)).reshape(2,-1)
dy=(coords[0,:,None]-coords[0,None,:]).astype(np.int16)
dx=(coords[1,:,None]-coords[1,None,:]).astype(np.int16)
Cxx=c[dy%128,dx%128].reshape(64,64,64,64)
del dy,dx
Cbx=convolve1d(convolve1d(Cxx,taps,axis=0,mode="mirror"),taps,axis=1,mode="mirror")
Cbb=convolve1d(convolve1d(Cbx,taps,axis=2,mode="mirror"),taps,axis=3,mode="mirror")
Cxx=Cxx.reshape(4096,4096)
Cbx=Cbx.reshape(4096,4096)
Cbb=Cbb.reshape(4096,4096)
oy,ox=np.meshgrid(np.arange(0,64,2),np.arange(0,64,2),indexing="ij")
sy=np.repeat(np.arange(-1,2),5)
sx=np.tile(np.arange(-2,3),3)
py=oy.reshape(-1,1)+sy
px=ox.reshape(-1,1)+sx
valid=(py>=0)&(py<64)&(px>=0)&(px<64)
ids=np.clip(py,0,63)*64+np.clip(px,0,63)
Gxx=np.empty((15,15)); Gbx=np.empty((15,15)); Gbb=np.empty((15,15))
for i in range(15):
    for j in range(15):
        mask=valid[:,i]*valid[:,j]
        ix=(ids[:,i],ids[:,j])
        Gxx[i,j]=np.mean(Cxx[ix]*mask)
        Gbx[i,j]=np.mean(Cbx[ix]*mask)
        Gbb[i,j]=np.mean(Cbb[ix]*mask)
blur_variance=np.diag(Cbb).mean()
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
Ai=np.linalg.inv(A)
gamma=np.asarray(W["cam_gamma"])
noise=np.asarray(W["cam_noise"])
r=A.sum(axis=1)
umin,umax=(1-r)/2,(1+r)/2
umean=.5+(A@mu)/4
uvar=blur_variance*np.diag(A@Ccol@A.T)/16
lo=np.maximum(umin,umean-np.sqrt(2*uvar))
hi=np.minimum(umax,umean+np.sqrt(2*uvar))
yl=.5*(2*lo)**gamma
yh=.5*(2*hi)**gamma
slope=(hi-lo)/(yh-yl)
uc=.5*(gamma*slope)**(1/(1-gamma))
yc=.5*(2*uc)**gamma
chord_intercept=lo-slope*yl
gap=slope*yc+chord_intercept-uc
beta_minimax=4*(.5*slope+chord_intercept-gap/2-.5)
# Bounded scalar moment model: beta distribution on each attainable sensor interval,
# with mean and variance supplied by the weight-derived operator above.
frac=(umean-umin)/(umax-umin)
vfrac=uvar/(umax-umin)**2
concentration=frac*(1-frac)/vfrac-1
ba=frac*concentration
bb=(1-frac)*concentration
def sensor_power(q):
    q=np.broadcast_to(q,(3,))
    return (2*umin)**q*hyp2f1(-q,ba,ba+bb,-(umax-umin)/umin)
# Second-order sensor-noise correction to the known response mean.
expected_t=2*(sensor_power(gamma)-1)
expected_t+=4*gamma*(gamma-1)*(noise[0]**2*sensor_power(gamma-2)
                                  +.5*noise[1]**2*sensor_power(gamma-1))
beta=(4*umean-2)-slope*expected_t
sensor_noise_var=16*slope**2*gamma**2*(
    noise[0]**2*sensor_power(2*gamma-2)+.5*noise[1]**2*sensor_power(2*gamma-1))
N=Ai@np.diag(sensor_noise_var)@Ai.T
print("prior raw RGB center",.5+.25*mu)
print("sensor means / standard deviations",umean,np.sqrt(uvar))
print("inverse response intervals",np.stack((lo,hi),axis=1))
print("inverse slopes",slope)
print("minimax offsets",beta_minimax,"moment-centered offsets",beta)
print("bounded scalar concentration",concentration)
print("recovered-color standardized noise covariance",N)
print("blurred / original marginal variance",blur_variance,c[0,0])
# Matrices for the 45-dimensional first-convolution kernel space.
fraction=valid.mean(axis=0)
Ctarget=np.kron(Ccol,Gxx)
Cobs=np.kron(Ccol,Gbb)+np.kron(N,np.diag(fraction))
Ccross=np.kron(Ccol,Gbx.T)  # target patch versus camera patch
R=K@Ccross
D=np.kron(np.eye(3),np.ones((15,1)))
invD=np.linalg.solve(Cobs,D)
H=D.T@invD
dc=(K@D)@np.linalg.solve(H,invD.T)
unconstrained=np.linalg.solve(Cobs,R.T).T
detail=unconstrained-(unconstrained@D)@np.linalg.solve(H,invD.T)
L=dc+detail
source_energy=np.einsum("oi,ij,oj->o",K,Ctarget,K)
dc_energy=np.einsum("oi,ij,oj->o",dc,Cobs,dc)
detail_energy=np.einsum("oi,ij,oj->o",detail,Cobs,detail)
gain=np.sqrt(np.maximum(source_energy-dc_energy,0)/np.maximum(detail_energy,1e-20))
Lmatched=dc+gain[:,None]*detail
for label,J in [("minimum-error",L),("energy-matched",Lmatched)]:
    out_energy=np.einsum("oi,ij,oj->o",J,Cobs,J)
    cross=np.einsum("oi,oi->o",R,J)
    corr=cross/np.sqrt(source_energy*out_energy)
    rel_error=(source_energy+out_energy-2*cross)/source_energy
    print(label,"relative error min/median/max",np.min(rel_error),np.median(rel_error),np.max(rel_error))
    print(label,"operator correlations",np.round(corr,4))
print("energy restoration factors",gain)
print("DC residual",np.max(np.abs(Lmatched@D-K@D)))
np.savez("/work/inverse_design.npz",K=K,L=L,Lmatched=Lmatched,dc=dc,detail=detail,
         gain=gain,Ctarget=Ctarget,Cobs=Cobs,Ccross=Ccross,source_energy=source_energy,
         mean=mu,slope=slope,beta=beta,beta_minimax=beta_minimax,
         fraction=fraction,A=A,N=N,Gxx=Gxx,Gbx=Gbx,Gbb=Gbb,Ccol=Ccol)
