# WHY: Build the analytically specified adapter by affine composition with the source weights.
# All parameters come from device-law priors or unlabelled artifact statistics, not predictions/labels.
import numpy as np
from scipy.fft import dct
s=dict(np.load('/work/source_copy.npz'))
stats=np.load('/work/device_statistics.npz')
noise=np.load('/work/noise_statistics.npz')
n=48
p=float(stats['dropout_probability'])
v=(float(stats['fill_bpm'])-70)/15
pv=np.full(n,p); pv[0]=0.
A=np.diag(1/(1-pv))
c=-pv*v/(1-pv)

# DCT heat kernel: reflected-boundary Gaussian smoothing.
ell=(float(noise['noise_variance'])/
     max(float(noise['curvature_variance'])-0.5,0.5))**0.25
sigma=np.sqrt(2)*ell
Q=dct(np.eye(n),type=2,axis=0,norm='ortho')
freq=np.pi*np.arange(n)/n
G=Q.T@np.diag(np.exp(-0.5*(sigma*freq)**2))@Q
J=np.ones((n,n))/n
S=(1-p)*G+p*J

# The first reported HR bin cannot be dropped. Use it as a local boundary anchor.
anchor=np.exp(-np.arange(n)/sigma)
e0=np.zeros(n); e0[0]=1
S=S+np.outer(anchor,e0-S[0])

# The prior-mean inverse EMA coefficient, E[(1-alpha)/alpha].
ema_lag=np.log(0.3/0.1)/(0.3-0.1)-1
D=np.eye(n)
for t in range(1,n):
    D[t,t]+=ema_lag
    D[t,t-1]-=ema_lag

# Advance corrected HR to match the step timestamps, with constant end extension.
R=np.zeros((n,n))
for t in range(n):
    R[t,min(t+4,n-1)]=1
F=R@D@S
T=np.zeros((96,96))
T[:48,:48]=F@A
T[48:,48:]=1.10*np.eye(n)
offset=np.zeros(96); offset[:48]=F@c

out={k:a.copy().astype(np.float64) for k,a in s.items()}
out['W1']=s['W1']@T
out['b1']=s['b1']+s['W1']@offset
np.savez('/work/answer.npz',**out)

# A bias-only ablation is recorded for mechanistic comparison, not candidate selection.
T0=np.eye(96); T0[:48,:48]=A
c0=np.zeros(96); c0[:48]=c
ab={k:a.copy().astype(np.float64) for k,a in s.items()}
ab['W1']=s['W1']@T0
ab['b1']=s['b1']+s['W1']@c0
np.savez('/work/bias_only.npz',**ab)
np.savez('/work/adapter_design.npz',T=T,offset=offset,p=p,fill=v,
    smoothing_sigma=sigma,ema_lag=ema_lag)

# Weight-only sensitivity calculation, not network evaluation.
noise_cov=np.diag(np.r_[0.,np.full(47,float(noise['noise_variance'])/225)])
raw=s['W1'][:,:48]
adapt=raw@F
base_energy=np.trace(raw@noise_cov@raw.T)
adapt_energy=np.trace(adapt@noise_cov@adapt.T)
print("p:",p,"smoothing sigma (bins):",sigma,"inverse-EMA lag:",ema_lag)
print("HR constant preservation error:",np.max(np.abs(F@np.ones(n)-1)))
print("first-layer noise energy before/after filtering:",base_energy,adapt_energy)
print("noise-energy ratio:",adapt_energy/base_energy)
print("W1 and b1 norms:",np.linalg.norm(out['W1']),np.linalg.norm(out['b1']))
print("Unchanged:",[k for k in ['W2','b2','W3','b3'] if np.array_equal(out[k],s[k])])
print("All submitted arrays finite:",all(np.isfinite(a).all() for a in out.values()))
