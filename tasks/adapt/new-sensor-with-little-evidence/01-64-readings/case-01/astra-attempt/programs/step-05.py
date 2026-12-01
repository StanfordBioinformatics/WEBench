# WHY: Integrate the bounded sensor-parameter posterior from means/covariances, avoiding network evaluations.
import sys, time
sys.path.insert(0,"/work")
import numpy as np
from sensor_model import potential, lo, hi
M=np.load("/work/joint_map.npz")
scales=np.sqrt(np.diag(np.linalg.inv(M["H"])))
ulo,uhi=lo/scales,hi/scales
width=uhi-ulo

def reflect(u,v):
    t=(u-ulo)%(2*width)
    flip=t>width
    return ulo+np.where(flip,2*width-t,t), np.where(flip,-v,v)

def run(seed, ns=14000, burn=2500):
    rng=np.random.default_rng(seed)
    p=np.minimum(np.maximum(M["params"]+rng.normal(size=24)*scales*.05,lo+1e-5),hi-1e-5)
    u=p/scales
    f,g=potential(p)
    eps=.25
    samples=np.empty((ns,24))
    fs=np.empty(ns)
    accepts=0
    for it in range(burn+ns):
        v0=rng.normal(size=24)
        v=v0-.5*eps*(g*scales)
        un=u.copy()
        steps=int(rng.integers(12,27))
        for j in range(steps):
            un,v=reflect(un+eps*v,v)
            fn,gn=potential(un*scales)
            v-=eps*(gn*scales)*(0.5 if j==steps-1 else 1.)
        logacc=min(0.,f-fn+.5*(v0@v0-v@v))
        if np.log(rng.random())<logacc:
            u,f,g=un,fn,gn
            if it>=burn: accepts+=1
        if it<2000:
            eps=np.clip(eps*np.exp((np.exp(logacc)-.85)*.07/(1+it/100)**.5),.03,.7)
        if it>=burn:
            samples[it-burn]=u*scales
            fs[it-burn]=f
    return samples,fs,accepts/ns,eps

start=time.time()
chains=[]; energies=[]
for seed in [1701,2903,4079,5839]:
    s,f,a,e=run(seed)
    chains.append(s); energies.append(f)
    print("chain",seed,"acceptance",round(a,4),"step",round(e,4),"mean objective",round(f.mean(),4),flush=True)
chains=np.array(chains)
samples=chains.reshape(-1,24)
# Split-Rhat and conservative autocorrelation-based effective sample sizes.
split=np.concatenate([chains[:,:7000],chains[:,7000:]],axis=0)
k,nc,dim=split.shape
within=split.var(axis=1,ddof=1).mean(axis=0)
between=nc*split.mean(axis=1).var(axis=0,ddof=1)
rhat=np.sqrt(((nc-1)/nc*within+between/nc)/within)
ess=[]
for j in range(dim):
    x=chains[:,:,j]-chains[:,:,j].mean(axis=1,keepdims=True)
    n=x.shape[1]
    z=np.fft.rfft(x,n=2*n,axis=1)
    ac=np.fft.irfft(z*z.conj(),n=2*n,axis=1)[:,:n]
    ac=(ac/ac[:,[0]]).mean(axis=0)
    tau=1.
    for lag in range(1,min(n-1,3000),2):
        pair=ac[lag]+ac[lag+1]
        if pair<=0:break
        tau+=2*pair
    ess.append(chains.shape[0]*n/max(tau,1.))
np.set_printoptions(precision=6,suppress=True,linewidth=170)
print("posterior mean",samples.mean(axis=0))
print("posterior sd",samples.std(axis=0))
print("2.5% quantiles",np.quantile(samples,.025,axis=0))
print("97.5% quantiles",np.quantile(samples,.975,axis=0))
print("Rhat",rhat)
print("ESS",np.array(ess).astype(int))
print("elapsed seconds",time.time()-start)
np.savez("/work/sensor_posterior.npz",chains=chains,samples=samples,energies=np.array(energies),
         scales=scales,rhat=rhat,ess=np.array(ess))
