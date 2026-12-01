# WHY: Compare parameter-derived filter metrics and their agreement with stored BN variances; no activations or examples are computed.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
a=w['conv6_w'][:,:,:,0]
C=w['fc1_w']
g5=w['bn5_gamma']; t5=w['bn5_beta']/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
p=ndtr(t5)
m5=g5*(phi+t5*p)
v5=g5*g5*((1+t5*t5)*p+t5*phi)-m5*m5
v=w['conv5_w'].reshape(128,-1)
v=v/np.linalg.norm(v,axis=1)[:,None]
G5=v@v.T
# A positive-semidefinite polynomial metric derived entirely from conv5 and BN5 parameters.
q=[g5*p,g5*phi/np.sqrt(2),-g5*t5*phi/np.sqrt(6),
   g5*(t5*t5-1)*phi/np.sqrt(24)]
S5=sum(np.outer(z,z)*G5**(i+1) for i,z in enumerate(q))
S5+=np.diag(np.maximum(v5-np.diag(S5),0))
pad=1-np.abs(np.arange(-3,4))/8
base=np.einsum('oiy,ij,pjy,y->op',a,S5,a,pad,optimize=True)
dc=np.einsum('oiy,ij,pjz,y,z->op',a,S5,a,pad,pad,optimize=True)
baseI=np.einsum('oiy,i,piy,y->op',a,v5,a,pad,optimize=True)
dcI=np.einsum('oiy,i,piz,y,z->op',a,v5,a,pad,pad,optimize=True)
cn=C/np.linalg.norm(C,axis=0)
CG=cn.T@cn
idx=np.triu_indices(128,1)
norm=lambda G:G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
raw=a.reshape(128,-1)@a.reshape(128,-1).T
for name,G in [('raw',raw),('BN5 diagonal',baseI),('BN5 diagonal DC',dcI),('conv5 polynomial',base),('conv5 polynomial DC',dc)]:
    print(name,'fc1 cosine alignment',np.corrcoef(norm(G)[idx],CG[idx])[0,1],
          'variance range',np.quantile(np.diag(G),[0,.5,1]))
D=np.stack([np.diag(baseI),np.diag(dcI),np.diag(base),np.diag(dc)],axis=1)
coef,res=nnls(D/w['bn6_var'][:,None],np.ones(128))
print('nonnegative parameter-metric mixture from BN variance tensors',coef,'relative RMS residual',res/np.sqrt(128))
mix=sum(z*G for z,G in zip(coef,[baseI,dcI,base,dc]))
print('mixture fc1 cosine alignment',np.corrcoef(norm(mix)[idx],CG[idx])[0,1])
print('folded filter norm / BN gamma quantiles',np.quantile(np.linalg.norm(a.reshape(128,-1),axis=1)/np.sqrt(w['bn6_var']+1e-5),[0,.1,.5,.9,1]))
print('metric eigenvalue top-14/28 shares')
for name,G in [('raw',norm(raw)),('mixture',norm(mix))]:
    e=np.linalg.eigvalsh(G)[::-1]
    print(name,[e[:k].sum()/e.sum() for k in [14,28]],'smallest',e[-1])
np.savez('/work/metrics.npz',raw=norm(raw),mixture=norm(mix),base=base,dc=dc,coef=coef,S5=S5)
