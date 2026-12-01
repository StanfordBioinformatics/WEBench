# WHY: Implement convex coefficient reconstruction and DC-regularized tensor factorization, and measure their weight-space errors without executing a network.
from pathlib import Path
code=r'''
def simplex_rows(X):
    U=np.sort(X,axis=1)[:,::-1]
    css=np.cumsum(U,axis=1)-1
    j=np.arange(1,X.shape[1]+1)[None,:]
    count=np.sum(U-css/j>0,axis=1)
    theta=css[np.arange(len(X)),count-1]/count
    return np.maximum(X-theta[:,None],0)

def convex_reconstruct(F,T,Rinit,dispersion=.5,iterations=500):
    # Minimize ||F-RT||^2 plus dispersion of the coefficient rows mixed by R.
    G=T@T.T
    Q=(1-dispersion)*G
    C=F@T.T-.5*dispersion*np.diag(G)[None,:]
    L=max(float(np.linalg.eigvalsh(Q)[-1]),1e-12)
    R=Rinit.copy(); Y=R.copy(); t=1.
    for it in range(iterations):
        new=simplex_rows(Y-(Y@Q-C)/L)
        if np.max(np.abs(new-R))<1e-9:
            R=new; break
        tn=(1+np.sqrt(1+4*t*t))/2
        Y=new+(t-1)/tn*(new-R)
        R=new; t=tn
    return R

def tensor_error(K,P,h,Gc,Gs,importance):
    E=K-P[:,:,None]*h[None,:,:]
    return float(np.dot(importance,np.diag(kernel_gram(E,Gc,Gs))))

def dc_relaxed_separable(K,d,Gc,Gs,importance,iterations=25):
    P,h=dc_separable(K,d,Gc,importance)
    D=K@d
    penalty=8*np.trace(Gs)/(d@d)
    G=Gs+penalty*np.outer(d,d)
    invd=np.linalg.solve(G,d)
    invd/=d@invd
    best=(tensor_error(K,P,h,Gc,G,importance),P.copy(),h.copy())
    for it in range(iterations):
        M=Gc*(h@G@h.T)
        rhs=np.einsum('ij,ojr,rs,is->oi',Gc,K,G,h,optimize=True)
        ridge=1e-7*max(float(np.trace(M)/len(M)),1e-12)
        P=np.linalg.solve(M+ridge*np.eye(len(M)),rhs.T).T
        M=(P.T@(importance[:,None]*P))*Gc
        rhs=np.einsum('ij,oi,o,ojr->ir',Gc,P,importance,K,optimize=True)
        ridge=1e-6*max(float(np.trace(M)/len(M)),1e-12)
        prior=np.ones_like(h)/d.sum()
        h=np.linalg.solve(M+ridge*np.eye(len(M)),rhs+ridge*prior)
        h+=(1-h@d)[:,None]*invd[None,:]
        err=tensor_error(K,P,h,Gc,G,importance)
        if err<best[0]: best=(err,P.copy(),h.copy())
    return best[1],best[2]
'''
p=Path('/work/weight_design.py');p.write_text(p.read_text()+code)
import sys,numpy as np
sys.path.insert(0,'/work')
from weight_design import *
M=np.load('/work/construction_metadata.npz'); S=setups()
for l in range(2,7):
    K=M[f'prototype{l}']; Gc=M[f'Gin{l}']; w=M[f'importance{l}']
    d=S[l]['dt']; Gs=S[l]['Gt']
    P,h=dc_separable(K,d,Gc,w)
    P2,h2=dc_relaxed_separable(K,d,Gc,Gs,w)
    e1=tensor_error(K,P,h,Gc,Gs,w)
    e2=tensor_error(K,P2,h2,Gc,Gs,w)
    dc=np.linalg.norm(P2-K@d)/np.linalg.norm(K@d)
    print('layer',l,'spatial coefficient error',round(e1,5),'->',round(e2,5),
          'relative DC change',round(float(dc),5))
