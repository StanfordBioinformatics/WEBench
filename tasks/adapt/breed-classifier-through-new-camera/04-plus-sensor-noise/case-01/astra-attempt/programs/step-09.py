# WHY: Write the final analytic camera-compensated weights; every calculation is on weights, geometry, or camera equations.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import hyp2f1
prior=np.load("/work/final_prior.npz")
mu=prior["mean"]; Ccol=prior["color_cov"]; P=prior["power"]
fraction=prior["fraction"]; M=prior["mask_cov"]
K=np.asarray(W["conv1_w"]).reshape(32,45)
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
Ai=np.linalg.inv(A)
gamma=np.asarray(W["cam_gamma"]); noise=np.asarray(W["cam_noise"])
taps=np.asarray(W["cam_blur"])
c=np.fft.ifft2(P).real
coords=np.indices((64,64)).reshape(2,-1)
dy=(coords[0,:,None]-coords[0,None,:]).astype(np.int16)
dx=(coords[1,:,None]-coords[1,None,:]).astype(np.int16)
Cxx=c[dy%128,dx%128].reshape(64,64,64,64)
del dy,dx
Cbx=convolve1d(convolve1d(Cxx,taps,axis=0,mode="mirror"),taps,axis=1,mode="mirror")
Cbb=convolve1d(convolve1d(Cbx,taps,axis=2,mode="mirror"),taps,axis=3,mode="mirror")
Cxx=Cxx.reshape(4096,4096); Cbx=Cbx.reshape(4096,4096); Cbb=Cbb.reshape(4096,4096)
blur_var=np.diag(Cbb).mean()
oy,ox=np.meshgrid(np.arange(0,64,2),np.arange(0,64,2),indexing="ij")
sy=np.repeat(np.arange(-1,2),5); sx=np.tile(np.arange(-2,3),3)
py=oy.reshape(-1,1)+sy; px=ox.reshape(-1,1)+sx
valid=(py>=0)&(py<64)&(px>=0)&(px<64)
ids=np.clip(py,0,63)*64+np.clip(px,0,63)
Gxx=np.empty((15,15)); Gbx=np.empty((15,15)); Gbb=np.empty((15,15))
for i in range(15):
    for j in range(15):
        mask=valid[:,i]*valid[:,j]; ix=(ids[:,i],ids[:,j])
        Gxx[i,j]=np.mean(Cxx[ix]*mask)
        Gbx[i,j]=np.mean(Cbx[ix]*mask)
        Gbb[i,j]=np.mean(Cbb[ix]*mask)
del Cxx,Cbx,Cbb
# Analytic first-order polynomial component of the known scalar camera response.
umean=.5+(A@mu)/4
uvar=blur_var*np.diag(A@Ccol@A.T)/16
r=A.sum(1); lo=(1-r)/2; hi=(1+r)/2
frac=(umean-lo)/(hi-lo); vf=uvar/(hi-lo)**2
kap=frac*(1-frac)/vf-1; aa=frac*kap
assert np.all(kap>0)
def moment(q):
    return (2*lo)**q*hyp2f1(-q,aa,kap,-(hi-lo)/lo)
expected_t=2*(moment(gamma)-1)
expected_t+=4*gamma*(gamma-1)*(noise[0]**2*moment(gamma-2)+
                                      .5*noise[1]**2*moment(gamma-1))
covzt=4*(moment(gamma+1)-2*umean*moment(gamma))
covzt+=8*gamma*(gamma-1)*(
    noise[0]**2*(moment(gamma-1)-2*umean*moment(gamma-2))+
    .5*noise[1]**2*(moment(gamma)-2*umean*moment(gamma-1)))
slope=16*uvar/covzt
beta=(4*umean-2)-slope*expected_t
sensor_var=16*slope**2*gamma**2*(
    noise[0]**2*moment(2*gamma-2)+.5*noise[1]**2*moment(2*gamma-1))
N=Ai@np.diag(sensor_var)@Ai.T
qmean=mu-Ai@beta
# Include both within-image covariance and padding-induced mean variation.
Ctarget=np.kron(Ccol,Gxx)+np.kron(np.outer(mu,mu),M)
Cobs=np.kron(Ccol,Gbb)+np.kron(N,np.diag(fraction))+np.kron(np.outer(qmean,qmean),M)
Ccross=np.kron(Ccol,Gbx.T)+np.kron(np.outer(mu,qmean),M)
Ctarget=(Ctarget+Ctarget.T)/2; Cobs=(Cobs+Cobs.T)/2
R=K@Ccross
D=np.kron(np.eye(3),np.ones((15,1)))
invD=np.linalg.solve(Cobs,D)
projection=np.linalg.solve(D.T@invD,invD.T)
dc=(K@D)@projection
free=np.linalg.solve(Cobs,R.T).T
detail=free-(free@D)@projection
energy=np.einsum("oi,ij,oj->o",K,Ctarget,K)
edc=np.einsum("oi,ij,oj->o",dc,Cobs,dc)
edetail=np.einsum("oi,ij,oj->o",detail,Cobs,detail)
assert np.all(energy>edc) and np.all(edetail>0)
gain=np.sqrt((energy-edc)/edetail)
J=dc+gain[:,None]*detail
# Fold inverse response and inverse color mixing into the first convolution.
T=Ai*slope[None,:]
new_w=np.einsum("ochw,cd->odhw",J.reshape(32,3,3,5),T)
source_mean=np.einsum("ocs,s,c->o",K.reshape(32,3,15),fraction,mu)
camera_mean=np.einsum("ocs,s,c->o",J.reshape(32,3,15),fraction,qmean)
new_b=np.asarray(W["conv1_b"])+source_mean-camera_mean
names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.array(W[name],dtype=np.float64,copy=True) for name in names}
answer["conv1_w"]=np.asarray(new_w,dtype=np.float64)
answer["conv1_b"]=np.asarray(new_b,dtype=np.float64)
for name,a in answer.items():
    assert a.shape==W[name].shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
out_energy=np.einsum("oi,ij,oj->o",J,Cobs,J)
cross=np.einsum("oi,oi->o",R,J)
relerr=(energy+out_energy-2*cross)/energy
dc_error=np.max(np.abs(J@D-K@D))
energy_error=np.max(np.abs(out_energy/energy-1))
print("saved /work/answer.npz with",len(answer),"float64 arrays")
print("response slopes",slope,"offsets",beta)
print("DC constraint error",dc_error)
print("relative energy constraint error",energy_error)
print("linearized operator relative error min/median/max",relerr.min(),np.median(relerr),relerr.max())
print("energy restoration range",gain.min(),gain.max())
print("conv1 weight range",new_w.min(),new_w.max(),"bias range",new_b.min(),new_b.max())
print("unchanged later arrays",all(np.array_equal(answer[n],W[n]) for n in names[2:]))
np.savez("/work/final_design_diagnostics.npz",slope=slope,beta=beta,
         color_cov=Ccol,mean=mu,kernel=J,noise_cov=N,gain=gain,
         relative_operator_error=relerr,dc_error=dc_error,energy_error=energy_error)
