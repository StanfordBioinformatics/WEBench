# WHY: Estimate a color/spatial kernel metric from a smooth natural-image spectrum and the BN-folded weight norms.
from pathlib import Path
Path('/work/prior.py').write_text(r'''
import numpy as np
from scipy.optimize import least_squares
N=128
ff=np.fft.fftfreq(N)
fy,fx=np.meshgrid(ff,ff,indexing='ij')
rad2=fy**2+fx**2
r0=1.2/64
an2=(fx**2-fy**2)/(rad2+r0*r0)
an4=(fx**4-6*(fx*fy)**2+fy**4)/(rad2+r0*r0)**2
# Columns: luminance, red-blue and green-magenta directions.
U=np.array([[1,1,-1],[1,0,2],[1,-1,-1]],dtype=float)
U/=np.linalg.norm(U,axis=0)
ry=np.repeat(np.arange(-1,2),5)
rx=np.tile(np.arange(-2,3),3)
D=tuple([a[:,None]-a[None,:] for a in (ry,rx)])
def valid(x):
    return (x>=0)&(x<64)
def pairmask(y,x):
    def m(r):
        ok=valid(r[None,:]+2*np.arange(32)[:,None]).astype(float)
        return ok.T@ok/32
    return m(y)*m(x)
mask=pairmask(ry,rx)
# Log standard deviations in opponent space, correlation parameters,
# radial slopes, high-freq taper and angular modulation.
pars0=np.array([np.log(1.68),np.log(.37),np.log(.19),
                 0.,0.,0., 1.95,.5,2.2, 0.,.3])
sig=np.array([.16,.38,.45, .33,.33,.45, .32,.28,2., .20,.30])
def spec(p):
    base=rad2+r0*r0
    log0=-(p[6]/2)*np.log(base)-p[8]*rad2+p[9]*an2+p[10]*an4
    log1=log0-p[7]/2*np.log(base)-rad2
    p0,p1=np.exp(log0),np.exp(log1)
    p0/=p0.mean(); p1/=p1.mean()
    # Cholesky parameterization in the opponent basis
    a,b,c=np.tanh(p[3:6])
    m=np.array([[1,0,0],[a,np.sqrt(1-a*a),0],[b,c*np.sqrt(1-b*b),np.sqrt((1-b*b)*(1-c*c))]])
    m=np.exp(p[:3])[:,None]*m
    M=m@m.T
    P2=np.sqrt(p0*p1)
    return M,np.array([p0,P2,p1])
def spec_rgb(p):
    M,P=spec(p)
    k=np.array([[0,1,1],[1,2,2],[1,2,2]])
    return np.einsum('ia,abxy,jb->ijxy',U,M[:,:,None,None]*P[k],U,optimize=True)
def priorfit(w,b,verbose=True):
    w=w.reshape(-1,3,15)
    wop=np.einsum('ca,icp->iap',U,w)
    def norms(p):
        M,P=spec(p)
        ker=np.fft.ifft2(P).real
        C=ker[:,D[0],D[1]]*mask
        k=np.array([[0,1,1],[1,2,2],[1,2,2]])
        return np.sqrt(np.einsum('iap,abpq,ibq->i',wop,M[:,:,None,None]*C[k],wop,optimize=True))
    def err(p):
        return np.r_[np.log(norms(p))/.065,(p-pars0)/sig]
    res=least_squares(err,pars0)
    p=res.x
    if verbose:
        print('prior scales etc:',np.round(p,3))
        print('source metric norms, before and after')
        print(np.round(np.array([norms(pars0), norms(p)]).T,3))
        print('color covariance',spec_rgb(p).mean((2,3)))
    # estimate location using source biases and DC sums (shrinks beta towards zero)
    dc=w.sum(2)
    mu=np.linalg.lstsq(dc,-b,rcond=None)[0]
    return p,mu
''')
import sys
sys.path.insert(0,'/work')
from prior import *
p,mu=priorfit(W['conv1_w'],W['conv1_b'])
np.savez('/work/prior.npz',p=p,mu=mu)
