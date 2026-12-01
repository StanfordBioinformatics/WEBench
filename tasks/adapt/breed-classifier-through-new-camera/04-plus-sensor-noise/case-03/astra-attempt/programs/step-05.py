# WHY: Construct an analytic first-layer camera adapter using only supplied weights,
# camera equations, and a fixed multiscale coefficient-space metric. No network is run.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm

D=np.load("/work/source_weights.npz")
ref=np.load("/work/design_reference.npz")
names=[k for k in D.files if not k.startswith("cam_")]
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
K=D["conv1_w"].reshape(32,45)
mu=ref["mean"]
scales=ref["scales"]
sw=ref["scale_weights"]
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]
n0,n1=D["cam_noise"]
h=D["cam_blur"]

# A fixed bounded-intensity metric: beta concentration 4, RGB correlation 0.9.
# Its reference colour is derived solely from the folded-bias decomposition.
pmean=.5+.25*mu
channel_var=16*pmean*(1-pmean)/5
C=np.sqrt(channel_var[:,None]*channel_var[None,:]) * (.9*np.ones((3,3))+.1*np.eye(3))

# Exact 64-pixel reflection blur matrix, directly from the camera specification.
size=64
B=np.zeros((size,size),dtype=np.float64)
for i in range(size):
    for off,t in zip(range(-5,6),h):
        j=i+off
        if j<0: j=-j
        if j>=size: j=2*size-2-j
        B[i,j]+=t

centers=np.arange(0,size,2)
rows=centers[:,None]+np.arange(-1,2)[None,:]
cols=centers[:,None]+np.arange(-2,3)[None,:]
vr=(rows>=0)&(rows<size)
vc=(cols>=0)&(cols<size)
ri=np.clip(rows,0,size-1)
ci=np.clip(cols,0,size-1)

def patches(M,idx,valid):
    return M[idx[:,:,None],idx[:,None,:]]*valid[:,:,None]*valid[:,None,:]

Rxx=np.zeros((15,15))
Rxb=np.zeros((15,15))
Rbb=np.zeros((15,15))
Rbb_local=np.zeros((32,32,15,15))
blur_point_energy=0.
dist=np.arange(size)[:,None]-np.arange(size)[None,:]
for ell,w in zip(scales,sw):
    R=np.exp(-dist.astype(float)**2/(2*ell**2))
    RB=R@B.T
    BRB=B@RB
    for M,acc in ((R,Rxx),(RB,Rxb),(BRB,Rbb)):
        pr=patches(M,ri,vr)
        pc=patches(M,ci,vc)
        acc+=w*np.kron(pr.mean(0),pc.mean(0))
    pr=patches(BRB,ri,vr)
    pc=patches(BRB,ci,vc)
    joint=np.einsum("aik,bjl->abijkl",pr,pc).reshape(32,32,15,15)
    Rbb_local+=w*joint
    blur_point_energy+=w*np.mean(np.diag(BRB))**2

coverage=np.outer(vr.mean(0),vc.mean(0)).reshape(15)
noise_spatial=np.diag(coverage)
residual_spatial=np.mean(Rbb_local**2,axis=(0,1))/blur_point_energy**2

# Scalar bounded-domain camera integrals, including the specified sensor noise.
# These describe the camera only; they are not classifier examples.
sensor_mean=.5+A@mu/4
sensor_C=A@C@A.T
sensor_var=np.diag(sensor_C)*blur_point_energy/16
low=.5-.5*A.sum(1)
high=.5+.5*A.sum(1)
hn,hw=roots_hermitenorm(32)
hw=hw/hw.sum()
mean_y=np.zeros(3)
slope=np.zeros(3)
noise_y=np.zeros(3)
curve_residual=np.zeros(3)
beta_parameters=[]
for c in range(3):
    t=(sensor_mean[c]-low[c])/(high[c]-low[c])
    vt=sensor_var[c]/(high[c]-low[c])**2
    concentration=t*(1-t)/vt-1
    aa=t*concentration
    bb=(1-t)*concentration
    assert aa>0 and bb>0
    beta_parameters.append((aa,bb))
    nodes,qw=roots_jacobi(96,bb-1,aa-1)
    qw=qw/qw.sum()
    u=low[c]+(high[c]-low[c])*(nodes+1)/2
    sensor_sd=np.sqrt(n0*n0+n1*n1*u)
    noisy=np.clip(u[:,None]+sensor_sd[:,None]*hn[None,:],0,1)
    response=.5*(2*noisy)**gamma[c]
    conditional_mean=response@hw
    conditional_var=(response**2)@hw-conditional_mean**2
    mean_y[c]=qw@conditional_mean
    slope[c]=(qw@((u-sensor_mean[c])*conditional_mean))/sensor_var[c]
    noise_y[c]=qw@conditional_var
    curve_residual[c]=max(0.,qw@((conditional_mean-mean_y[c])**2)
                          -slope[c]**2*sensor_var[c])

T=np.diag(slope)@A
# Low-frequency curvature residual is represented by the Schur-square metric.
sensor_corr=sensor_C/np.sqrt(np.outer(np.diag(sensor_C),np.diag(sensor_C)))
Ncurve=16*np.sqrt(np.outer(curve_residual,curve_residual))*sensor_corr**2
Nnoise=np.diag(16*noise_y)
Q=np.kron(T@C@T.T,Rbb)+np.kron(Nnoise,noise_spatial)+np.kron(Ncurve,residual_spatial)
Q=(Q+Q.T)/2
Cross=np.kron(C@T.T,Rxb)
Target=np.kron(C,Rxx)

# This is a 45-by-45 coefficient-space inverse problem against stored kernels.
adapt=np.linalg.solve(Q,(K@Cross).T).T

# Preserve each stored filter's norm in the stated coefficient-space metric.
target_energy=np.sum((K@Target)*K,axis=1)
adapt_energy=np.sum((adapt@Q)*adapt,axis=1)
norm_gain=np.sqrt(target_energy/adapt_energy)
adapt*=norm_gain[:,None]

# Fold the affine reference correction into the convolution bias, with the
# exact average padding coverage for this architecture.
old_sums=np.einsum("ocp,p->oc",K.reshape(32,3,15),coverage)
new_sums=np.einsum("ocp,p->oc",adapt.reshape(32,3,15),coverage)
camera_reference=4*(mean_y-.5)
out["conv1_w"]=adapt.reshape(32,3,3,5)
out["conv1_b"]=D["conv1_b"]+old_sums@mu-new_sums@camera_reference

np.savez("/work/answer.npz",**out)
np.savez("/work/adapter_diagnostics.npz",
         C=C,Rxx=Rxx,Rxb=Rxb,Rbb=Rbb,Q=Q,Cross=Cross,Target=Target,
         mean=mu,camera_reference=camera_reference,slope=slope,
         norm_gain=norm_gain,target_energy=target_energy,
         adapted_energy=adapt_energy,curve_residual=curve_residual,
         noise_y=noise_y,coverage=coverage)
print("reference RGB:",pmean)
print("metric colour covariance:\n",C)
print("blur metric point energy:",blur_point_energy)
print("camera beta parameters:",beta_parameters)
print("response slopes:",slope,"(mid-grey slopes:",gamma,")")
print("standardized camera reference:",camera_reference)
print("camera noise variances:",noise_y)
print("camera curvature residual variances:",curve_residual)
print("coefficient-system condition number:",np.linalg.cond(Q))
print("filter norm multipliers:",np.round(norm_gain,4))
print("target filter metric energies:",np.round(target_energy,3))
print("conv1 weight norms: source",np.linalg.norm(K),"adapted",np.linalg.norm(adapt))
print("conv1 bias range:",out["conv1_b"].min(),out["conv1_b"].max())
print("saved:", "/work/answer.npz", "arrays:",len(out))
