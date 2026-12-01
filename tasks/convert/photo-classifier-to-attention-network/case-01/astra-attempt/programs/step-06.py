# WHY: Measure low-rank reconstruction of patch-local convolution filters under a weight-derived metric.
import numpy as np
w=np.load('/work/source_weights.npz'); d=np.load('/work/derived.npz')
F=np.zeros((128,192))
sites=[(2,2),(2,5),(5,2),(5,5)]
for s,(r,c) in enumerate(sites):
    for o in range(32):
        f=F[s*32+o].reshape(3,8,8)
        f[:,r-1:r+2,c-2:c+3]=w['conv1_w'][o]
S=d['cov']
ev,V=np.linalg.eigh(S); Sh=(V*np.sqrt(ev))@V.T
Si=(V/np.sqrt(ev))@V.T
# Normalize channels so compression does not favor only large filters.
importance=np.tile(1/np.maximum(d['gamma1'],.1),4)
U,s,Vt=np.linalg.svd((F*importance[:,None])@Sh,full_matrices=False)
for r in [12,16,20,24,28,32,40,48,64]:
    print('rank',r,'metric energy',float((s[:r]**2).sum()/(s*s).sum()))
r=20
E=Vt[:r]@Si
A=(U[:,:r]*s[:r])/importance[:,None]
var_full=np.einsum('ij,jk,ik->i',F,S,F)
var_approx=np.sum(A*A,axis=1)
print('per-filter retained energy quantiles',np.quantile(var_approx/var_full,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/patch_factors.npz',F=F,E=E,A=A,var_full=var_full,var_approx=var_approx)
