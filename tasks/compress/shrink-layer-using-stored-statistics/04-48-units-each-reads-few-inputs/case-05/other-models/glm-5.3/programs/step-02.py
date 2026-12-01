# WHY: Analytic analysis from weights only. (1) recover mu from m1=W1 mu+b1; (2) closed-form marginal
# moments of h_i = relu(g1_i*(z1_i-m1_i)/sqrt(v1_i)+be1_i) since z1_i~N(m1_i,v1_i) marginally;
# (3) compare E[h] implied by m2 = W2 E[h]+b2 and test whether v2 matches the independence hypothesis.
import numpy as np
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']

# (1) mu
res = np.linalg.lstsq(W1, m1-b1, rcond=None)
mu = res[0]
print('mu =', np.round(mu,6))
print('||W1 mu + b1 - m1|| =', np.linalg.norm(W1@mu+b1-m1))
print('rank W1 =', np.linalg.matrix_rank(W1), 'svals', np.round(np.linalg.svd(W1,compute_uv=False),6))

# (2) marginal moments of h
from math import erf, pi
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a = g1/np.sqrt(v1); s = np.abs(a); c = be1.copy()
z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z) + s*phi(z)
Eh2 = (c*c + s*s)*Phi(z) + c*s*phi(z)
Varh = Eh2 - Eh**2
print('E[h] (marginal closed form):', np.round(Eh,6))

# (3) E[h] from m2
res2 = np.linalg.lstsq(W2, m2-b2, rcond=None)
Eh2fit = res2[0]
print('E[h] from m2 lstsq   :', np.round(Eh2fit,6))
print('max abs diff:', np.abs(Eh-Eh2fit).max(), ' rel:', np.abs(Eh-Eh2fit).max()/np.abs(Eh).max())
print('residual ||W2 Eh + b2 - m2||:', np.linalg.norm(W2@Eh+b2-m2))

# (4) independence hypothesis test: v2_j = sum_i W2[j,i]^2 Var(h_i)?
pred = (W2**2) @ Varh
print('v2  pred(indep) maxrelerr:', np.abs(pred-v2).max()/np.abs(v2).min())
print('v2[:6]', np.round(v2[:6],8)); print('pred[:6]', np.round(pred[:6],8))
np.savez('/work/stats.npz', mu=mu, Eh=Eh, Varh=Varh, Eh2=Eh2)
