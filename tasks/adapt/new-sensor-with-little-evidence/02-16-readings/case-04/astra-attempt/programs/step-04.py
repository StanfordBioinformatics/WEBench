# WHY: Sample uncertainty in the physical sensor parameters using only source/deployment moments, then compute an analytic minimum-mean-square affine correction. No network is evaluated.
import numpy as np
from scipy.special import ndtr, ndtri
import time
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
mode = np.load("/work/sensor_mode.npz")["v"]
q = D["planes"].astype(int).ravel()
C = T["C"][np.ix_(q,q)]
S = T["S"][np.ix_(q,q)]
mu, m = D["mu"][q], T["m"][q]
n = int(T["n"])
Ci = np.linalg.inv(C)
lim = 4*np.pi/9
rng = np.random.default_rng(304991)
nc, steps, burn, thin = 24, 30000, 6000, 12
v0 = np.r_[mode[:12], mode[12:][q]]
v = np.tile(v0,(nc,1))
lo = np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo

def reflect(x, low, high):
    w = high-low
    y = (x-low) % (2*w)
    return low+np.where(y<=w,y,2*w-y)

v = reflect(v+rng.normal(size=v.shape)*np.r_[np.full(6,.12),np.full(6,.08),np.full(12,.2)],lo,hi)

def AB(v):
    A = np.zeros((len(v),12,12))
    B = np.zeros_like(A)
    c, s = np.cos(v[:,:6]), np.sin(v[:,:6])
    g = np.exp(v[:,6:12])
    for b in range(6):
        i,j=2*b,2*b+1
        A[:,i,i]=g[:,b]*c[:,b]; A[:,j,j]=g[:,b]*c[:,b]
        A[:,i,j]=-g[:,b]*s[:,b]; A[:,j,i]=g[:,b]*s[:,b]
        B[:,i,i]=c[:,b]/g[:,b]; B[:,j,j]=c[:,b]/g[:,b]
        B[:,i,j]=s[:,b]/g[:,b]; B[:,j,i]=-s[:,b]/g[:,b]
    return A,B

def loss(v):
    _,B=AB(v)
    r=np.einsum("nij,nj->ni",B,m-v[:,12:])-mu
    cov=B@S@B.transpose(0,2,1)
    return 2*n*v[:,6:12].sum(axis=1)+n/2*(np.einsum("ij,nij->n",Ci,cov)+np.einsum("ni,ij,nj->n",r,Ci,r))

cur=loss(v)
proposal=np.tile([.13,.105],(6,1))
accept=np.zeros(6)
window=np.zeros(6)
samples=[]
start=time.time()
for it in range(steps):
    for b in rng.permutation(6):
        vv=v.copy()
        vv[:,[b,b+6]] += rng.normal(size=(nc,2))*proposal[b]
        vv[:,b]=reflect(vv[:,b],-lim,lim)
        vv[:,b+6]=reflect(vv[:,b+6],-.4,.4)
        ll=loss(vv)
        ok=np.log(rng.random(nc))<cur-ll
        v[ok]=vv[ok]; cur[ok]=ll[ok]
        accept[b]+=ok.sum()
        window[b]+=ok.sum()
    A,B=AB(v)
    Q=n*(B.transpose(0,2,1)@Ci@B)
    center=m-np.einsum("nij,j->ni",A,mu)
    beta=v[:,12:].copy()
    for j in rng.permutation(12):
        cm=beta[:,j]-np.einsum("ni,ni->n",Q[:,j,:],beta-center)/Q[:,j,j]
        sd=1/np.sqrt(Q[:,j,j])
        a=(-1.5-cm)/sd; bb=(1.5-cm)/sd
        flip=a>0
        aa=np.where(flip,-bb,a)
        zz=np.where(flip,-a,bb)
        p=ndtr(aa)+rng.random(nc)*(ndtr(zz)-ndtr(aa))
        z=ndtri(np.clip(p,np.finfo(float).tiny,1-np.finfo(float).eps))
        beta[:,j]=cm+sd*np.where(flip,-z,z)
    v[:,12:]=beta
    cur=loss(v)
    if it<burn and (it+1)%200==0:
        rate=window/(200*nc)
        proposal *= np.exp(np.clip(rate-.35,-.2,.2))[:,None]
        window[:]=0
    if it>=burn and (it-burn)%thin==0:
        samples.append(v.copy())
samples=np.stack(samples)
# Standard split-chain diagnostic, purely for posterior-sampling convergence.
halves=np.concatenate([samples[:len(samples)//2],samples[len(samples)//2:]],axis=1)
within=halves.var(axis=0,ddof=1).mean(axis=0)
between=len(halves)*halves.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((len(halves)-1)/len(halves)*within+between/len(halves))/within)
flat=samples.reshape(-1,24)
print("sampling seconds:",time.time()-start)
print("acceptance:",accept/(steps*nc))
print("maximum split R-hat:",rhat.max())
print("posterior angle mean/sd in degrees:\n",np.degrees(np.stack([flat[:,:6].mean(0),flat[:,:6].std(0)])))
print("posterior gain mean/sd:\n",np.stack([np.exp(flat[:,6:12]).mean(0),np.exp(flat[:,6:12]).std(0)]))
beta=flat[:,12:][:,np.argsort(q)]
print("posterior offset mean:",beta.mean(0))
print("posterior offset sd:",beta.std(0))
np.savez_compressed("/work/sensor_posterior.npz",samples=samples,q=q,rhat=rhat,proposal=proposal)
