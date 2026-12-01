# WHY: Integrate a bounded sensor-calibration model using deployment mean/covariance.
# This computes no network output or activation and uses no labels or behavioral targets.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C,S,m,pairs=M["C"],M["S"],M["m"],M["pairs"]
mu=D["mu"]
rng=np.random.default_rng(59248)
n=4
N=500000

def quad(k,lo,hi):
    a,w=leggauss(k)
    return (lo+hi)/2+(hi-lo)/2*a, w*(hi-lo)/2

theta,wt=quad(96,-4*np.pi/9,4*np.pi/9)
ell,wg=quad(40,-.4,.4)
beta,wb=quad(28,-1.5,1.5)
tt,ll=np.meshgrid(theta,ell,indexing="ij")
tg=np.stack([tt.ravel(),ll.ravel()],axis=-1)
logwtg=(np.log(wt)[:,None]+np.log(wg)[None,:]).ravel()
b0,b1=np.meshgrid(beta,beta,indexing="ij")
betas=np.stack([b0.ravel(),b1.ravel()],axis=-1)
logwb=(np.log(wb)[:,None]+np.log(wb)[None,:]).ravel()

samples=np.empty((N,6,4),dtype=np.float64)
pair_stats=[]
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]
    sb=S[np.ix_(ij,ij)]
    c,s=np.cos(tg[:,0]),np.sin(tg[:,0])
    R=np.stack([c,-s,s,c],axis=-1).reshape(-1,2,2)
    A=np.exp(tg[:,1,None,None])*R
    B=np.exp(-tg[:,1,None,None])*R.transpose(0,2,1)
    K=np.einsum("nji,jk,nkl->nil",B,np.linalg.inv(cb),B,optimize=True)
    beta_hat=m[ij]-np.einsum("nij,j->ni",A,mu[ij])
    r=betas[None,:,:]-beta_hat[:,None,:]
    q=np.einsum("nbi,nij,nbj->nb",r,K,r,optimize=True)
    covterm=np.einsum("nij,ji->n",K,sb)
    logweights=(-2*n*tg[:,1,None]-.5*n*(covterm[:,None]+q)
                +logwtg[:,None]+logwb[None,:])
    logZ=logsumexp(logweights)
    probabilities=np.exp(logweights-logZ)
    ptg=probabilities.sum(1)
    pb=probabilities.sum(0)
    flatcdf=np.cumsum(probabilities.ravel())
    flatcdf[-1]=1.
    idx=np.searchsorted(flatcdf,rng.random(N))
    itg,ib=np.divmod(idx,len(betas))
    samples[:,b,:2]=tg[itg]
    samples[:,b,2:]=betas[ib]
    mtg=ptg@tg
    stg=np.sqrt(ptg@(tg-mtg)**2)
    mb=pb@betas
    stb=np.sqrt(pb@(betas-mb)**2)
    print("pair",b,"theta/loggain mean",mtg,"sd",stg,
          "beta mean",mb,"sd",stb)
    pair_stats.append(np.r_[mtg,stg,mb,stb])

np.save("/work/calibration_samples.npy",samples)
np.save("/work/pair_posterior_stats.npy",np.array(pair_stats))
print("Saved",N,"independent proposals for the joint calibration posterior.")
