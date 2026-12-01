# WHY: Infer the hidden sensor parameters from supplied moment summaries under
# a Gaussian maximum-entropy model, without classifier outputs or activations.
import os, time
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
M=np.load('/work/moments.npz')
pairs=M['pairs']; order=pairs.ravel()
mu=M['mu'][order]; m=M['m'][order]
C=M['C'][np.ix_(order,order)]
T=M['T'][np.ix_(order,order)]
n=int(M['n']); B=np.linalg.inv(C)
ev,U=np.linalg.eigh(T)
L=U[:,ev>1e-10]*np.sqrt(ev[ev>1e-10])
r=L.shape[1]
rng=np.random.default_rng(41027)
chains=32; sweeps=24000; burn=6000; thin=12
lo=np.array([-4*np.pi/9,-.4,-1.5,-1.5])
hi=-lo
width=hi-lo
p=rng.uniform(lo,hi,size=(chains,6,4))
steps=np.tile([.22,.13,.30,.30],(6,1))
def block_u(pb,b):
    c=np.cos(pb[:,0])*np.exp(-pb[:,1])
    s=np.sin(pb[:,0])*np.exp(-pb[:,1])
    raw=np.broadcast_to(L[2*b:2*b+2],(chains,2,r)).copy()
    raw=np.concatenate([raw,(m[2*b:2*b+2]-pb[:,2:])[:,:,None]],axis=2)
    out=np.empty_like(raw)
    out[:,0]=c[:,None]*raw[:,0]+s[:,None]*raw[:,1]
    out[:,1]=-s[:,None]*raw[:,0]+c[:,None]*raw[:,1]
    out[:,:,-1]-=mu[2*b:2*b+2]
    return out
V=np.concatenate([block_u(p[:,b],b) for b in range(6)],axis=1)
K=np.einsum('ij,cjr->cir',B,V)
acc=np.zeros(6); tries=np.zeros(6)
records=[]
t0=time.time()
for it in range(sweeps):
    for b in range(6):
        ix=slice(2*b,2*b+2)
        prop=p[:,b]+rng.normal(size=(chains,4))*steps[b]
        if it%17==0:
            prop=p[:,b].copy()
            prop[:,0]=rng.uniform(lo[0],hi[0],chains)
        a=(prop-lo)%(2*width)
        prop=lo+np.minimum(a,2*width-a)
        nv=block_u(prop,b)
        dv=nv-V[:,ix]
        dq=2*np.einsum('cir,cir->c',dv,K[:,ix])
        dq+=np.einsum('cir,ij,cjr->c',dv,B[ix,ix],dv)
        de=.5*n*dq+2*n*(prop[:,1]-p[:,b,1])
        take=np.log(rng.random(chains)) < -de
        dv[~take]=0
        K+=np.einsum('ij,cjr->cir',B[:,ix],dv)
        V[:,ix]+=dv
        p[take,b]=prop[take]
        acc[b]+=take.sum(); tries[b]+=chains
    if it<burn and (it+1)%300==0:
        rate=acc/tries
        steps*=np.exp(np.clip(rate-.35,-.12,.12))[:,None]
        acc[:]=0; tries[:]=0
    if it==burn-1:
        acc[:]=0; tries[:]=0
    if it>=burn and (it-burn)%thin==0:
        records.append(p.copy())
draws=np.stack(records)
np.savez_compressed('/work/calibration_posterior.npz',draws=draws,order=order)
flat=draws.reshape(-1,6,4)
np.set_printoptions(precision=4,suppress=True)
print('seconds',round(time.time()-t0,2),'saved draws',flat.shape[0])
print('acceptance',acc/tries)
for b in range(6):
    print('pair',b,'mean [angle degrees, loggain, offsets]',
          np.mean(flat[:,b],axis=0)*[180/np.pi,1,1,1])
    print('  10/50/90 percentiles',np.quantile(flat[:,b],[.1,.5,.9],axis=0)*[180/np.pi,1,1,1])
# Gelman-Rubin chain diagnostic for the statistical sampler.
N=draws.shape[0]
chainmean=draws.mean(axis=0)
between=N*np.var(chainmean,axis=0,ddof=1)
within=np.mean(np.var(draws,axis=0,ddof=1),axis=0)
rhat=np.sqrt(((N-1)/N*within+between/N)/within)
print('Rhat max',rhat.max())
print('Rhat',rhat)
