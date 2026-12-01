# WHY: same analysis, using scipy.special.erf for vectorized computation.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
mu = np.linalg.solve(W1, m1-b1)
print('mu =', np.round(mu,6))
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s = np.abs(a); c = be1.copy()
z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z) + s*phi(z)
Eh2 = (c*c + s*s)*Phi(z) + c*s*phi(z)
Varh = Eh2 - Eh**2
print('E[h] closed-form :', np.round(Eh,6))
Eh2fit = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('E[h] from m2 lstsq:', np.round(Eh2fit,6))
print('max abs diff:', np.abs(Eh-Eh2fit).max(), 'rel to max|Eh|:', np.abs(Eh-Eh2fit).max()/np.abs(Eh).max())
print('residual ||W2 Eh + b2 - m2||:', np.linalg.norm(W2@Eh+b2-m2))
pred = (W2**2) @ Varh
print('v2  pred(indep) maxrelerr:', np.abs(pred-v2).max()/np.abs(v2).min())
print('v2[:6] ', np.round(v2[:6],8)); print('pred[:6]', np.round(pred[:6],8))
np.savez('/work/stats.npz', mu=mu, Eh=Eh, Varh=Varh, Eh2=Eh2)
