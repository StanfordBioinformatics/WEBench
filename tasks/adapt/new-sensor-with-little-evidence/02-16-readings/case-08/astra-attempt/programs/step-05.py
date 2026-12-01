# WHY: Numerically integrate a bounded, Gaussian moment model of the sensor; no network outputs or activations are used.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

D=np.load('/work/calibration_stats.npz')
C=D['C']; scatter=D['scatter']; m=D['m']; mu=D['mu']
planes=D['planes']; n=int(D['n'])
L=4*np.pi/9
a,wa=leggauss(240); ell,we=leggauss(120)
theta=L*a; logg=.4*ell
tt,ee=np.meshgrid(theta,logg,indexing='ij')
quadw=(L*wa[:,None])*(.4*we[None,:])
tt=tt.ravel(); ee=ee.ravel(); quadw=quadw.ravel()
co=np.cos(tt); si=np.sin(tt); gg=np.exp(ee)
R=np.zeros((len(tt),2,2))
R[:,0,0]=co; R[:,0,1]=-si; R[:,1,0]=si; R[:,1,1]=co
A=gg[:,None,None]*R
q,wq=leggauss(96)
out={'theta':tt,'logg':ee,'A':A}
for b,ix in enumerate(planes):
    cb=C[np.ix_(ix,ix)]; sb=scatter[np.ix_(ix,ix)]
    V=A@cb@A.transpose(0,2,1)
    Vi=np.linalg.inv(V)
    center=A@mu[ix]
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2)/n)
    rho=V[:,0,1]/np.sqrt(V[:,0,0]*V[:,1,1])
    lo=(center-1.5-m[ix])/sd
    hi=(center+1.5-m[ix])/sd
    lo1=np.maximum(lo[:,0],-11)
    hi1=np.minimum(hi[:,0],11)
    u=(lo1[:,None]+hi1[:,None])/2+(hi1-lo1)[:,None]*q/2
    zhi=(hi[:,1,None]-rho[:,None]*u)/np.sqrt(1-rho*rho)[:,None]
    zlo=(lo[:,1,None]-rho[:,None]*u)/np.sqrt(1-rho*rho)[:,None]
    integrand=np.exp(-u*u/2)/np.sqrt(2*np.pi)*(ndtr(zhi)-ndtr(zlo))
    mass=np.sum(integrand*wq,axis=1)*(hi1-lo1)/2
    logp=-2*(n-1)*ee-.5*np.einsum('nij,ji->n',Vi,sb)+np.log(np.maximum(mass,1e-300))+np.log(quadw)
    p=np.exp(logp-logp.max()); p/=p.sum()
    out[f'p{b}']=p
    def stats(x):
        mean=p@x
        sdv=np.sqrt(p@((x-mean)**2))
        return [mean,sdv]
    print('pair',ix,'angle mean/sd degrees',np.array(stats(tt))*180/np.pi,
          'loggain mean/sd',stats(ee),'gain mean',p@gg,
          'boundary-near angle probability',p[np.abs(tt)>70*np.pi/180].sum())
np.savez('/work/block_posterior.npz',**out)
