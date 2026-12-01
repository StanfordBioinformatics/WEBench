# WHY: Inspect first-layer color/spatial weight components and fit a structured
# kernel metric to weight-derived scale constraints, without network execution.
import numpy as np
from scipy.optimize import nnls
W=np.load('/work/source_weights.npz')
G=np.load('/work/channel_gauges.npz')
A=W['conv1_w']; b=W['conv1_b']; m=G['m1']
rgb=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
rgb/=np.linalg.norm(rgb,axis=1)[:,None]
B=np.einsum('dc,ocyx->odyx',rgb,A)
for i in range(32):
    print(i,'color-component norms',np.round(np.linalg.norm(B[i],axis=(1,2)),3),
          'bias',round(b[i],3),'gauge',round(m[i],3))
print('aggregate RGB weight gram',np.round(np.einsum('ocyx,odyx->cd',A,A),3))
# PSD spatial kernels, each with an RGB luminance/chrominance component.
coords=np.array([(y,x) for y in range(3) for x in range(5)])
dist2=((coords[:,None]-coords[None,:])**2).sum(2)
basis=[]; names=[]
for ci in range(3):
    color=np.outer(rgb[ci],rgb[ci])
    for length in [.35,.7,1.2,2,4,10,1000]:
        spatial=np.exp(-dist2/(2*length**2))
        basis.append(np.kron(color,spatial))
        names.append((ci,length))
Aflat=A.reshape(32,-1)
V=np.stack([np.einsum('oi,ij,oj->o',Aflat,C,Aflat) for C in basis],axis=1)
# A scale constraint from the folded-bias gauge; it is not measured activity.
target=(np.sqrt(2*np.pi)*np.maximum(m-.5*b,.05))**2
coef,res=nnls(V/target[:,None],np.ones(32))
C=sum(c*K for c,K in zip(coef,basis))
C+=.0001*np.trace(C)/45*np.eye(45)
print('metric coefficients',[(names[i],round(c,5)) for i,c in enumerate(coef) if c>1e-5])
print('relative energy balance',np.round((V@coef)/target,3),'residual',res)
idx=np.array([i for i in range(45) if i%5 in (1,2,3)])
Ctt=C[np.ix_(idx,idx)]
R=C[:,idx]@np.linalg.inv(Ctt)
Ap=Aflat@R
Gram=Aflat@C@Aflat.T
Gramp=Ap@Ctt@Ap.T
corr=Gramp/np.sqrt(np.diag(Gramp)[:,None]*np.diag(Gramp)[None,:])
np.fill_diagonal(corr,-1)
print('projected nearest cos',np.round(np.quantile(corr.max(1),[0,.1,.5,.9,1]),3))
print('retained metric energy',np.round(np.diag(Gramp)/np.diag(Gram),3))
print('same-color metric',np.round(C[5:10,5:10],3))
np.savez('/work/structured_metric.npz',C=C,Csmall=Ctt,R=R,
         projected=Ap.reshape(32,3,3,3),G=Gram,Gp=Gramp,coef=coef)
