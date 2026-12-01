# WHY: (1) fix the marginal-moment formula for h_i=relu(s_i t_i + c_i) with t_i~N(0,1) standardized,
# and validate against E[h] uniquely determined by m2 = W2 E[h]+b2 (W2 has rank 48);
# (2) test whether Sigma could be isotropic or diagonal using v1_i = w_i^T Sigma w_i;
# (3) compute the singular spectra relevant to rank-12 truncation under two covariance assumptions.
import numpy as np
from scipy.special import erf
d = np.load('/work/loaded.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2))); phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
s = np.abs(g1); c = be1.copy(); z = c/np.where(s>0,s,1e-300)
Eh = c*Phi(z)+s*phi(z); Eh2 = (c*c+s*s)*Phi(z)+c*s*phi(z); Varh = Eh2-Eh**2
Ehf = np.linalg.lstsq(W2, m2-b2, rcond=None)[0]
print('||W2 Eh+b2-m2|| =', np.linalg.norm(W2@Eh+b2-m2))
print('max|Eh-Ehf| =', np.abs(Eh-Ehf).max(), ' max Varh=%.4g'%Varh.max())
print('Eh[:8] closed:', np.round(Eh[:8],6)); print('Ehf[:8] lstsq:', np.round(Ehf[:8],6))
print('Varh[:8]:', np.round(Varh[:8],6))
# denominator scale
print('sum g2^2 =', float((g2**2).sum()), ' sum g2^2/v2 =', float((g2**2/v2).sum()))
# (2) Sigma structure tests
nw2 = (W1**2).sum(axis=1)
r = v1/nw2
print('v1/||w||^2: mean=%.5g std=%.5g min=%.5g max=%.5g'%(r.mean(),r.std(),r.min(),r.max()))
A = (W1**2)  # v1_i = sum_k A[i,k] d_k
dlsq = np.linalg.lstsq(A, v1, rcond=None)[0]
res = A@dlsq - v1
print('diagonal Sigma lstsq: d=',np.round(dlsq,5),' resid rel=',np.abs(res).max()/v1.mean())
print('rank of A(48x12):',np.linalg.matrix_rank(A))
# (3) spectra for rank-12 truncation
Dw = g2**2/v2
K1 = np.diag(np.sqrt(Dw)) @ W2                      # right weighting = identity
K2 = np.diag(np.sqrt(Dw)) @ W2 @ np.diag(np.sqrt(Varh))
den = float((g2**2).sum())
for nm,K in [('Sigma_h=I',K1),('Sigma_h=diag(Varh)',K2)]:
    sv = np.linalg.svd(K,compute_uv=False)
    err = float((sv[12:]**2).sum())/den
    print('%s: best-rank-12 rel err = %.5f ; sv[:14]=%s'%(nm,err,np.round(sv[:14],3)))
print('gate =', d['gate'])
np.savez('/work/stats2.npz', Eh=Eh, Varh=Varh, Ehf=Ehf, Dw=Dw, den=den)
