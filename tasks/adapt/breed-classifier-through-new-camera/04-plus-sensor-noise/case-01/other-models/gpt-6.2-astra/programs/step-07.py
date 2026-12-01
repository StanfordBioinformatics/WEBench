# WHY: Factor very-low-frequency variation out of the spatial spectrum when inferring a metric from the weights.
from pathlib import Path
Path('/work/pr2.py').write_text(r'''
import numpy as np
from prior import N,rad2,an2,an4,D,U,mask,ry,rx
from scipy.special import expit
from scipy.optimize import least_squares
# Components of prior: a spatial spectrum and a random constant level (frequencies < ~1/64).
pars0=np.array([np.log(1.72),np.log(.38),np.log(.19),
                 0.,0.,0., 2.22,.46,2.9, 0.,.27, -1.0,-.30])
sig=np.array([.16,.39,.46, .30,.30,.38, .40,.35,2.9, .18,.23, 1.0,1.0])
def spec(p):
    r0=.60/64
    base=rad2+r0*r0
    log0=-(p[6]/2)*np.log(base)-p[8]*rad2+p[9]*an2+p[10]*an4
    log1=log0-p[7]/2*np.log(base)-rad2
    p0,p1=np.exp(log0),np.exp(log1)
    for P,t in [(p0,expit(p[11])),(p1,expit(p[12]))]:
        P*=((1-t)/P.mean()); P[0,0]+=t*N*N
    a,b,c=np.tanh(p[3:6])
    m=np.array([[1,0,0],[a,np.sqrt(1-a*a),0],[b,c*np.sqrt(1-b*b),np.sqrt((1-b*b)*(1-c*c))]])
    m=np.exp(p[:3])[:,None]*m
    return m@m.T,np.array([p0,np.sqrt(p0*p1),p1])
def spec_rgb(p):
    M,P=spec(p)
    k=np.array([[0,1,1],[1,2,2],[1,2,2]])
    return np.einsum('ia,abxy,jb->ijxy',U,M[:,:,None,None]*P[k],U,optimize=True)
def priorfit(W,verbose=True):
    w=W['conv1_w'].reshape(-1,3,15)
    wop=np.einsum('ca,icp->iap',U,w)
    def norms(p):
        M,P=spec(p)
        C=np.fft.ifft2(P).real[:,D[0],D[1]]*mask
        k=np.array([[0,1,1],[1,2,2],[1,2,2]])
        return np.sqrt(np.einsum('iap,abpq,ibq->i',wop,M[:,:,None,None]*C[k],wop,optimize=True))
    # Allow some dependence of BN gain on the size of the outgoing weights.
    outgoing=np.linalg.norm(W['conv2_w'].transpose(1,0,2,3).reshape(32,-1),axis=1)
    target=(outgoing/np.exp(np.log(outgoing).mean()))**.18
    def err(p):
        return np.r_[np.log(norms(p)/target)/.066,(p-pars0)/sig]
    p=least_squares(err,pars0).x
    if verbose:
        print('spectrum parameters:',np.round(p,3))
        print('filter norms (interquartile range + min & max):',np.round(np.percentile(norms(p),[0,25,50,75,100]),3))
        print('norm residuals',np.round(norms(p)-target,3))
        print('color covariance',spec_rgb(p).mean((2,3)))
    dc=w.sum(2)
    return p,np.linalg.lstsq(dc,-W['conv1_b'],rcond=None)[0]
''')
import sys
sys.path.insert(0,'/work')
from pr2 import *
p,mu=priorfit(W)
K=spec_rgb(p).mean((0,1))
print("cumulative radial powers", [round(K[rad2<=f*f].sum()/K.sum(),3) for f in [.04,.10,.18,.25,.35,.5]])
print("diff rms @1 (vertical and horizontal)", (2*(K.mean()-np.fft.ifft2(K).real[[1,0],[0,1]]))**.5)
np.savez('/work/pr2.npz',p=p,mu=mu)
