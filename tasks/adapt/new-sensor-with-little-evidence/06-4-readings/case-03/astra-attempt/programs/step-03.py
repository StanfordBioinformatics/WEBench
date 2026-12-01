# WHY: Integrate a bounded sensor-parameter model using only supplied mean/covariance statistics;
# no network is evaluated, and no network behavior, labels, or targets enter the calculation.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C=M["C"]; m=M["mean"]; T=(int(M["n"])-1)*M["S"]
mu=D["mu"]; planes=M["planes"]; n=int(M["n"])
rng=np.random.default_rng(739183)
N=400000
theta=np.linspace(-4*np.pi/9,4*np.pi/9,161)
tw=np.ones(len(theta)); tw[[0,-1]]=0.5
lg,lw=leggauss(41); lg*=0.4; lw*=0.4
bn,bw=leggauss(25); bn*=1.5; bw*=1.5
b0,b1=np.meshgrid(bn,bn,indexing="ij")
betagrid=np.stack([b0.ravel(),b1.ravel()],axis=1)
betaw=(bw[:,None]*bw[None,:]).ravel()
th,ll=np.meshgrid(theta,lg,indexing="ij")
th=th.ravel(); ll=ll.ravel()
wtheta_lg=(tw[:,None]*lw[None,:]).ravel()
cos=np.cos(th); sin=np.sin(th); g=np.exp(ll)
R=np.stack([cos,-sin,sin,cos],axis=1).reshape(-1,2,2)
A=g[:,None,None]*R
B=np.swapaxes(R,1,2)/g[:,None,None]
samples=np.empty((N,6,4))
marginals=[]
for b,ij in enumerate(planes):
    Cb=C[np.ix_(ij,ij)]; Tb=T[np.ix_(ij,ij)]
    Qb=np.linalg.inv(Cb)
    Qnew=np.einsum("nki,kl,nlj->nij",B,Qb,B,optimize=True)
    md=m[ij]-np.einsum("nij,j->ni",A,mu[ij])
    delta=md[:,None,:]-betagrid[None,:,:]
    quad=(Qnew[:,0,0,None]*delta[:,:,0]**2+
          2*Qnew[:,0,1,None]*delta[:,:,0]*delta[:,:,1]+
          Qnew[:,1,1,None]*delta[:,:,1]**2)
    scatter=np.einsum("nij,ji->n",Qnew,Tb)
    logp=(-2*n*ll-0.5*scatter+np.log(wtheta_lg))[:,None]
    logp=logp-0.5*n*quad+np.log(betaw)[None,:]
    logp-=logsumexp(logp)
    probs=np.exp(logp)
    pm=probs.sum(1).reshape(len(theta),len(lg))
    marginals.append(pm)
    cdf=np.cumsum(probs.ravel()); cdf[-1]=1.
    choices=np.searchsorted(cdf,rng.random(N))
    it=choices//len(betagrid); ib=choices%len(betagrid)
    samples[:,b,0]=th[it]
    samples[:,b,1]=ll[it]
    samples[:,b,2:]=betagrid[ib]
    pt=pm.sum(1); pg=pm.sum(0)
    tc=np.cumsum(pt)
    quantiles=np.degrees(theta[np.searchsorted(tc,[.05,.5,.95])])
    print("pair",b,"angle 5/50/95% (deg)",quantiles,
          "P(theta>0)",pt[theta>0].sum(),
          "E[g]",pg@np.exp(lg),
          "E[beta]",probs.sum(0)@betagrid)
np.savez("/work/calibration_draws.npz",parameters=samples)
np.savez("/work/pair_marginals.npz",theta=theta,loggain=lg,probability=np.array(marginals))
print("Saved bounded sensor-parameter integration draws; these are not network inputs.")
