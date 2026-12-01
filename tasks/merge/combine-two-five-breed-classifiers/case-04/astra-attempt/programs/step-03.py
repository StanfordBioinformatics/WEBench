# WHY: Establish fixed weight-space metrics and inspect candidate merge costs; no network is evaluated.
import numpy as np
from scipy.linalg import block_diag
z=np.load('/work/sources.npz')
def spatial_metric(h,w,rho):
    y,x=np.indices((h,w))
    p=np.stack([y.ravel(),x.ravel()],1)
    return rho**np.abs(p[:,None]-p[None,:]).sum(2)
a=np.concatenate([z['A_c1_W'],z['B_c1_W']])
b=np.concatenate([z['A_c1_b'],z['B_c1_b']])
for rho in [0,.5,.8,.95]:
    S=spatial_metric(3,5,rho)
    C=.8*np.ones((3,3))+.2*np.eye(3)
    M=np.kron(C,S)
    V=a.reshape(32,-1)
    G=V@M@V.T+np.outer(b,b)
    n=np.sqrt(np.diag(G))
    corr=G/(n[:,None]*n[None,:])
    np.fill_diagonal(corr,-1)
    print('rho',rho,'best cosine',np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    pairs=[]
    used=set()
    for ind in np.argsort(-corr.ravel()):
        i,j=divmod(int(ind),32)
        if i==j or i in used or j in used: continue
        used.update([i,j])
        pairs.append((('A' if i<16 else 'B')+str(i%16),
                      ('A' if j<16 else 'B')+str(j%16),round(float(corr[i,j]),3)))
    print('disjoint pairs',pairs)
# Inspect spectral concentration of convolution kernels after spatial smoothing.
for s in ['A','B']:
    for l,rho in [('c1',.8),('c2',.6),('c3',.4)]:
        w=z[s+'_'+l+'_W'];n,c,h,k=w.shape
        S=spatial_metric(h,k,rho)
        G=np.einsum('ncs,st,mct->nm',w.reshape(n,c,-1),S,w.reshape(n,c,-1))
        e=np.linalg.eigvalsh(G)[::-1]
        print(s,l,'half-rank energy',round(e[:n//2].sum()/e.sum(),3))
