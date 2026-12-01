# WHY: inspect unit 28 parameters and check consistency of both E[h] estimates against m2 = W2 E[h] + b2.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
i = 28
print('g1[28]=%r v1[28]=%r be1[28]=%r m1[28]=%r b1[28]=%r' % (g1[i],v1[i],be1[i],m1[i],b1[i]))
print('W1 row28:', np.round(W1[i],6))
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2))); phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s=np.abs(a); c=be1.copy(); z=c/s
Eh = c*Phi(z)+s*phi(z)
print('s[28]=%.6g z[28]=%.6g'%(s[i],z[i]))
Ehf = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('residual with lstsq Eh:', np.linalg.norm(W2@Ehf+b2-m2))
print('rank W2 =', np.linalg.matrix_rank(W2), 'shape', W2.shape)
print('svals W2:', np.round(np.linalg.svd(W2,compute_uv=False),6))
print('Eh closed vs lstsq diff (excl 28):', np.abs(Eh-Ehf).max())
print('Eh[28]=%.6g Ehf[28]=%.6g'%(Eh[28],Ehf[28]))
print('v1 sorted (smallest 8):', np.round(np.sort(v1)[:8],10))
print('s sorted (largest 8):', np.round(np.sort(s)[-8:],6))
print('be1[28] vs others:', np.round(np.sort(be1)[-8:],6))
