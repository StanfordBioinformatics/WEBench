# WHY: Compute bounded sensor-parameter posteriors from means/covariances only, using a Gaussian moment model.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
q=np.load("/work/calibration_stats.npz")
C,S,m,mu,planes=[q[k] for k in ["C","S","m","mu","planes"]]
planes=planes.astype(int); n=int(q["n"])
nt,ng=501,201
limit=4*np.pi/9
ts=-limit+(np.arange(nt)+.5)*(2*limit/nt)
ls=-.4+(np.arange(ng)+.5)*(.8/ng)
theta,logg=np.meshgrid(ts,ls,indexing="ij")
theta=theta.ravel(); logg=logg.ravel()
ct,st=np.cos(theta),np.sin(theta)
g=np.exp(logg)
R=np.stack([ct,-st,st,ct],axis=-1).reshape(-1,2,2)
A=g[:,None,None]*R
u,wu=leggauss(64)
bgrid=1.5*u; bweight=1.5*wu
saved={"theta":theta,"logg":logg}
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    invcb=np.linalg.inv(cb)
    V=(A@cb@np.swapaxes(A,1,2))/n
    center=m[ij]-np.einsum("nij,j->ni",A,mu[ij])
    sig1=np.sqrt(V[:,0,0])
    ratio=V[:,1,0]/V[:,0,0]
    sig2=np.sqrt(V[:,1,1]-V[:,1,0]**2/V[:,0,0])
    prob=np.zeros(len(theta))
    for bv,bw in zip(bgrid,bweight):
        z=(bv-center[:,0])/sig1
        cm=center[:,1]+ratio*(bv-center[:,0])
        lo=(-1.5-cm)/sig2; hi=(1.5-cm)/sig2
        cdfdiff=np.where(lo>0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
        prob += bw*np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*sig1)*cdfdiff
    Vrot=np.swapaxes(R,1,2)@sb@R
    tr=np.einsum("ij,nji->n",invcb,Vrot)
    logp=-2*(n-1)*logg-.5*n*np.exp(-2*logg)*tr+np.log(np.maximum(prob,1e-300))
    w=np.exp(logp-logp.max()); w/=w.sum()
    saved[f"w{b}"]=w
    saved[f"prob{b}"]=prob
    def stats(v):
        avg=w@v
        return float(avg),float(np.sqrt(w@((v-avg)**2)))
    order=np.argsort(theta)
    def quant(v):
        i=np.argsort(v)
        return np.interp([.025,.5,.975],np.cumsum(w[i]),v[i])
    print("pair",b,"angle mean/sd (deg)",np.degrees(stats(theta)),
          "95%/median",np.degrees(quant(theta)))
    print(" log gain mean/sd",stats(logg),"95%/median",quant(logg),
          "mean offset-box probability",w@prob)
np.savez("/work/block_posterior_grids.npz",**saved)
