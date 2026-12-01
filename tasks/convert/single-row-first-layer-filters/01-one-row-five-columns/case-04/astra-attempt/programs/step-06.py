# WHY: Construct the 1x5 layer by weight-only covariance projection and a fixed discarded-norm bias correction.
# Padding masks describe geometry only. No network is evaluated and no behavioral targets are used.
import numpy as np
from scipy.optimize import least_squares

ws=np.asarray(W["conv1_w"],dtype=np.float64)
b=np.asarray(W["conv1_b"],dtype=np.float64)
w=ws.reshape(32,3,15)
v=np.asarray(W["conv2_w"],dtype=np.float64)

# Exact spatial validity fractions for the source's stride/padding.
pos=np.array([(y,x) for y in [-1,0,1] for x in range(-2,3)])
centres=np.array([(2*y,2*x) for y in range(32) for x in range(32)])
coords=centres[:,None,:]+pos[None,:,:]
valid=np.all((coords>=0)&(coords<64),axis=2).astype(np.float64)
av=valid.mean(axis=0)
M=valid.T@valid/len(valid)
Mmean=M-np.outer(av,av)
D=np.einsum("ocp,p->oc",w,av)
mean_design=np.column_stack([-D,np.ones(32)])
mean_fit=np.linalg.lstsq(mean_design,b,rcond=None)[0]
mu=mean_fit[:3]
beta=b+D@mu

# Stationary spectral shape and a positive-definite RGB covariance.
N=128
freq=(np.arange(N)-N//2)*2*np.pi/N
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=(fx*fx+fy*fy).ravel()
lags=[(y,x) for y in range(3) for x in range(5)]
basis=np.array([(np.cos(y*fy)*np.cos(x*fx)).ravel() for y,x in lags])
lookup=np.abs(pos[:,None,0]-pos[None,:,0])*5+np.abs(pos[:,None,1]-pos[None,:,1])
Q=np.empty((32,3,3,15),dtype=np.float64)
for j in range(15):
    Q[:,:,:,j]=np.einsum("ocp,odq,pq->ocd",w,w,M*(lookup==j))
color_mean_kernel=np.einsum("ocp,c->op",w,mu)
qmean=np.einsum("op,pq,oq->o",color_mean_kernel,Mmean,color_mean_kernel)
importance=np.sqrt(np.sum(v*v,axis=(0,2,3)))
li=np.log(importance)-np.log(importance).mean()
rg=np.array([1.,-1.,0.])/np.sqrt(2)
by=np.array([1.,1.,-2.])/np.sqrt(6)

def covariance(t):
    alpha,blur,amp,vg,vb,lq1,lq2,p=t
    spectrum=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur*blur*r2)
    cv=basis@spectrum/spectrum.sum()
    lum=np.array([1.,np.exp(vg),np.exp(vb)])
    color=np.exp(amp)*(np.outer(lum,lum)+np.exp(lq1)*np.outer(rg,rg)+np.exp(lq2)*np.outer(by,by))
    q=np.einsum("ocdj,cd,j->o",Q,color,cv)+qmean
    return q,cv,color

def norm_objective(t):
    q,_,_=covariance(t)
    aligned=np.log(np.maximum(q,1e-12))-2*t[-1]*li
    regularizer=.15*np.array([t[3]/.08,t[4]/.12,(t[5]-t[6])/.8,
                              (t[7]-.3)/.3,(t[0]-2.8)/1.,(t[1]-.4)/.6])
    return np.r_[aligned,regularizer]

t0=np.load("/work/refined_weight_prior.npz")["params"]
fit=least_squares(norm_objective,t0,
                  bounds=([1.5,0.,-3.,-.3,-.4,-6.,-6.,0.],
                          [4.5,1.5,3.,.3,.4,0.,0.,.9]),
                  max_nfev=400,ftol=1e-11,xtol=1e-11,gtol=1e-11)
q,cv,color=covariance(fit.x)
spatial=cv[lookup]
C=np.kron(color,spatial*M)+np.kron(np.outer(mu,mu),Mmean)

# Least squares between kernel tensors in this explicit covariance metric.
target_idx=(np.arange(3)[:,None]*15+np.arange(5,10)[None,:]).ravel()
Ctt=C[np.ix_(target_idx,target_idx)]
P=np.linalg.solve(Ctt,C[target_idx,:]).T
flat=w.reshape(32,45)
target_flat=flat@P
target=target_flat.reshape(32,3,1,5)
qs=np.einsum("oi,ij,oj->o",flat,C,flat)
qt=np.einsum("oi,ij,oj->o",target_flat,Ctt,target_flat)
lost_fraction=np.clip(1-qt/qs,0,1)
Dt=np.einsum("ocp,p->oc",target.reshape(32,3,5),av[5:10])

# Fixed half-wave-inspired norm rule: zero correction for no loss,
# approaching a positive constant replacement for a wholly discarded component.
bias_correction=(np.sqrt(qs)/np.sqrt(2*np.pi)-0.5*beta)*lost_fraction
target_bias=b+(D-Dt)@mu+bias_correction
target=np.asarray(target,dtype=np.float64)
target_bias=np.asarray(target_bias,dtype=np.float64)
assert target.shape==(32,3,1,5) and target_bias.shape==(32,)
assert np.isfinite(target).all() and np.isfinite(target_bias).all()
assert max(np.max(np.abs(target)),np.max(np.abs(target_bias)))<=1e6
np.savez("/work/answer.npz",conv1_w=target,conv1_b=target_bias)

print("Padding-aware bias/DC parameters:",np.round(mean_fit,5))
print("Bias/DC residual RMS:",np.sqrt(np.mean((b-mean_design@mean_fit)**2)))
print("Covariance parameters:",np.round(fit.x,5))
print("Norm-alignment residual RMS:",np.sqrt(np.mean(norm_objective(fit.x)[:32]**2)))
print("RGB covariance:\n",np.round(color,4))
print("Adjacent-pixel correlation:",spatial[7,8])
print("Projected/source kernel RMS:",np.round(np.sqrt(qt/qs),3))
print("Norm-based bias additions:",np.round(bias_correction,3))
print("Maximum absolute submitted weight and bias:",np.max(np.abs(target)),np.max(np.abs(target_bias)))
print("Saved /work/answer.npz")
np.savez("/work/conversion_diagnostics.npz",mu=mu,beta=beta,
         covariance=C,projection=P,source_norm_squared=qs,
         target_norm_squared=qt,bias_correction=bias_correction,params=fit.x)
