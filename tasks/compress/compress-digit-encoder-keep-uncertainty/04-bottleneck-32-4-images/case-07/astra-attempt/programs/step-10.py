# WHY: Build two additional weight-error SVD designs using fixed analytic kernels of weights and input moments.
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss
z=np.load('/work/source_weights.npz'); q=np.load('/work/design_metrics.npz')
w,b,m,l=[z[k] for k in ['W','b','M','L']]
mean=q['mean']; head=m.T@m+l.T@l
nodes,ww=leggauss(96)
def root(A):
    s,v=eigh((A+A.T)/2); s=np.maximum(s,1e-12)
    return (v*np.sqrt(s))@v.T,(v/np.sqrt(s))@v.T
def probability_kernel(C):
    cov=C-np.outer(mean,mean)
    G=w@cov@w.T
    ns=np.sqrt(np.maximum(np.diag(G),1e-14))
    corr=np.clip(G/np.outer(ns,ns),-1,1)
    alpha=(w@mean+b)/ns  # Linear multiplication by a supplied-data summary.
    pa=ndtr(alpha)
    a=alpha[:,None]; bb=alpha[None,:]
    theta=np.arcsin(corr)
    integral=np.zeros_like(corr)
    for t,weight in zip(nodes,ww):
        angle=.5*(t+1)*theta
        sn=np.sin(angle); cs2=np.maximum(np.cos(angle)**2,1e-30)
        exponent=-(a*a+bb*bb-2*a*bb*sn)/(2*cs2)
        integral+=weight*np.exp(np.minimum(0,exponent))
    gate=np.outer(pa,pa)+theta*integral/(4*np.pi)
    np.fill_diagonal(gate,pa)
    gate=(gate+gate.T)/2
    # PSD projection only removes possible quadrature roundoff.
    eig,vec=eigh(gate)
    gate=(vec*np.maximum(eig,0))@vec.T
    G0=w@C@w.T
    n0=np.sqrt(np.diag(G0))
    g0=.25+np.arcsin(np.clip(G0/np.outer(n0,n0),-1,1))/(2*np.pi)
    # Fixed quarter-share of the original symmetric kernel guards against uncertain means.
    H=head*(.75*gate+.25*g0)+1e-5*np.eye(128)
    return H
for name,ckey in [('bias_arc','Carc'),('bias_hybrid','Chyb')]:
    C=q[ckey]; H=probability_kernel(C)
    hs,hi=root(H); cs,ci=root(C)
    p,s,qt=np.linalg.svd(hs@w@cs,full_matrices=False)
    U=(hi@p[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*qt[:32])@ci
    np.savez('/work/'+name+'.npz',U=U,V=V)
    np.save('/work/'+name+'_metric.npy',H)
    print(name,'weight objective',np.linalg.norm(hs@(w-U@V)@cs)**2,
          'metric eigenvalue range',np.linalg.eigvalsh(H)[[0,-1]])
