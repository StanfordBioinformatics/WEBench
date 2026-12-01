# WHY: Construct alternative weight-Gram metrics using conv5 geometry and the fixed convolution/pooling layout.
import numpy as np
from scipy.linalg import eigh
S=np.load('/work/source_weights.npz')
T=np.load('/work/tensor_source.npz')
I=np.load('/work/input_geometry.npz')
F=T['U'].reshape(128,128,7)
C5=I['C5']
rhoh=0.5
rhow=0.75
# Stationary spatial Gram: each contraction is between filter weights, not activations.
Qd=[]
for delta in range(-7,8):
    Rh=rhoh**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:]+delta)
    G=np.einsum('ich,cd,hk,jdk->ij',F,C5,Rh,F,optimize=True)
    Qd.append(G)
scale=np.sqrt(np.diag(Qd[7]))
Qd=np.array([G/scale[:,None]/scale[None,:] for G in Qd])
Qgeo=Qd[7]
# A conservative mixed reference metric keeps every source direction well-conditioned.
Qbase=0.5*T['Q']+0.5*Qgeo
ev,E=eigh(Qbase)
X=E*np.sqrt(np.maximum(ev,1e-12))[None,:]
Xi=(E/np.sqrt(np.maximum(ev,1e-12))[None,:]).T
degs=np.arange(1,9)
wcol=np.array([(8+2*sum((8-d)*rhow**(p*d) for d in range(1,8)))/64 for p in degs])
wrow=np.array([(8-abs(d))/64 for d in range(-7,8)])
weights=wrow[:,None]*wcol[None,:]
print('cosine metric association',
      np.corrcoef(T['Q'][np.triu_indices(128,1)],Qgeo[np.triu_indices(128,1)])[0,1])
print('geometry variance scale',np.quantile(scale,[0,.1,.5,.9,1]))
print('mixed metric eigenvalues min/max',ev[0],ev[-1])
print('pooled width factors by tensor order',wcol)
np.savez('/work/spatial_metrics.npz',Qd=Qd,Qbase=Qbase,X=X,Xi=Xi,weights=weights)
