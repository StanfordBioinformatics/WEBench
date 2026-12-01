# WHY: recover mu from m1 = W1 mu + b1 and check the analytic E[h] against m2 = W2 E[h] + b2
import numpy as np
from scipy.special import ndtr, erf

d = np.load('/work/weights.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']

# Step A: mu
mu, res, rank, sv = np.linalg.lstsq(W1, m1 - b1, rcond=None)
print('lstsq residual:', res if len(res) else 0.0, 'rank', rank)
print('W1 mu + b1 vs m1 max abs err:', np.abs(W1@mu + b1 - m1).max())
print('mu:', np.round(mu,6))
print('|mu| max:', np.abs(mu).max())

# Step B: E[h] from marginals t_i ~ N(be1_i, g1_i^2)
phi = lambda z: np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
a = be1/np.maximum(g1,1e-300)
Eh = be1*ndtr(a) + np.abs(g1)*phi(a)
pred_m2 = W2 @ Eh + b2
print('m2 check: max abs err', np.abs(pred_m2 - m2).max(),
      ' rel', (np.abs(pred_m2-m2)/np.maximum(np.abs(m2),1e-12)).max())
# E[h^2] one-dimensional for later
Eh2 = (be1**2 + g1**2)*ndtr(a) + be1*np.abs(g1)*phi(a)
np.savez('/work/stepAB.npz', mu=mu, Eh=Eh, Eh2=Eh2)
print('Eh range', Eh.min(), Eh.max())
