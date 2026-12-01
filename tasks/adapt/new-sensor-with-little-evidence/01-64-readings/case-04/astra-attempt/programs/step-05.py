# WHY: Sample the posterior defined solely by supplied mean/covariance statistics
# and sensor bounds. No classifier outputs or activations are computed.
import numpy as np
import sys, time
sys.path.insert(0,"/work")
import sensor_model as sm

rng = np.random.default_rng(231904)
fit = np.load("/work/joint_fit.npz")
scale = np.sqrt(np.diag(fit["V"]))
lower, upper = sm.lo/scale, sm.hi/scale
width = upper-lower
chains = 32
y = fit["q"]/scale + rng.normal(size=(chains,24))*.2
y = np.clip(y,lower+1e-5,upper-1e-5)

def vg(y):
    u,g = sm.value_grad(y*scale)
    return u,g*scale

u,gy = vg(y)
eps = .14
burn = 1600
steps = 6400
saved = []
accepted = np.zeros(chains)
blockaccepted = 0.
t0 = time.time()
for it in range(steps):
    p0 = rng.normal(size=y.shape)
    p = p0-.5*eps*gy
    yn = y.copy()
    L = int(rng.integers(16,30))
    for j in range(L):
        yn += eps*p
        phase = (yn-lower)%(2*width)
        flip = phase>width
        yn = lower+np.where(flip,2*width-phase,phase)
        p = np.where(flip,-p,p)
        un,gn = vg(yn)
        p -= eps*gn*(.5 if j==L-1 else 1.)
    loga = u-un+.5*np.sum(p0*p0-p*p,axis=1)
    take = np.log(rng.uniform(size=chains)) < loga
    y[take],u[take],gy[take] = yn[take],un[take],gn[take]
    accepted += take
    blockaccepted += take.mean()
    if it<800 and (it+1)%100==0:
        eps *= np.exp(.6*(blockaccepted/100-.88))
        blockaccepted = 0.
    if it>=burn and (it-burn)%2==0:
        saved.append((y*scale).copy())
    if (it+1)%1600==0:
        print("transitions",it+1,"acceptance",accepted.mean()/(it+1),
              "step",eps,"seconds",time.time()-t0)

draws = np.stack(saved)
np.save("/work/sensor_posterior.npy",draws)
q = draws.reshape(-1,24)
mean = q.mean(axis=0)
sd = q.std(axis=0)
# Split-chain R-hat for statistical sampling diagnostics only.
half = len(draws)//2
splits = np.concatenate((draws[:half],draws[-half:]),axis=1)
N = len(splits)
within = splits.var(axis=0,ddof=1).mean(axis=0)
between = N*splits.mean(axis=0).var(axis=0,ddof=1)
rhat = np.sqrt(((N-1)/N*within+between/N)/within)
print("maximum split R-hat:",rhat.max())
print("posterior angle means(deg):",np.degrees(mean[:6]))
print("posterior angle SD(deg):",np.degrees(sd[:6]))
print("posterior mean gains:",np.exp(q[:,6:12]).mean(axis=0))
print("posterior log-gain SD:",sd[6:12])
beta = np.empty(12)
beta[sm.order] = mean[12:]
print("posterior mean offsets:",beta)
print("acceptance range:",(accepted/steps).min(),(accepted/steps).max())
np.savez("/work/posterior_diagnostics.npz",mean=mean,sd=sd,rhat=rhat,
         acceptance=accepted/steps,scale=scale)
