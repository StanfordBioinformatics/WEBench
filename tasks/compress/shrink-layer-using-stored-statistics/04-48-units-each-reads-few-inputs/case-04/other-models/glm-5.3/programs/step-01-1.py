# WHY: Load given arrays; check W1 rank (recoverability of mu), validate marginal
# moment formulas for h against m2 (E[W2 h]+b2=m2), inspect spectra of W2 with the
# known output weights D_j = g2_j^2/v2_j, since Var(y_j)=g2_j^2 makes the gate's
# denominator known (N * sum g2^2).
import numpy as np
from scipy.special import ndtr as Phi

def load(name):
    try:
        return np.asarray(W[name])
    except Exception:
        return np.asarray(getattr(W, name))

names = ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2','rank','gate']
A = {n: load(n) for n in names}
for n in names: print(n, A[n].shape, str(A[n].dtype))
W1,b1,m1,v1,g1,be1 = (A[n] for n in ['W1','b1','m1','v1','g1','be1'])
W2,b2,m2,v2,g2,be2 = (A[n] for n in ['W2','b2','m2','v2','g2','be2'])
print('rank=', A['rank'], 'gate=', A['gate'])
print('W1 svals:', np.array2string(np.linalg.svd(W1, compute_uv=False), precision=4))
print('cond W1:', np.linalg.cond(W1))
print('||m1-b1||, ||b1||:', np.linalg.norm(m1-b1), np.linalg.norm(b1))
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
print('mu:', np.array2string(mu, precision=6))
print('mu fit resid:', np.linalg.norm(W1@mu+b1-m1))
rowsq = (W1*W1).sum(1)
ratio = v1/rowsq
print('v1/||w_i||^2  min/med/max: %.6g %.6g %.6g' % (ratio.min(), np.median(ratio), ratio.max()))
dl = np.linalg.lstsq(W1*W1, v1, rcond=None)[0]
print('diag-Sigma lstsq resid rel:', np.linalg.norm((W1*W1)@dl-v1)/np.linalg.norm(v1), 'd:', np.round(dl,6))
sg = np.abs(g1); pos = sg>0
arg = np.where(pos, be1/np.where(pos,sg,1.0), 0.0)
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
Eh = np.where(pos, be1*Phi(arg)+sg*phi(arg), np.maximum(be1,0.0))
print('Eh vs m2 check rel err:', np.linalg.norm(W2@Eh+b2-m2)/np.linalg.norm(m2-b2))
print('sum g2^2:', (g2*g2).sum())
Ds = np.sqrt(g2*g2/v2)[:,None]
sv = np.linalg.svd(Ds*W2, compute_uv=False)
print('sv(D^.5 W2):', np.array2string(sv, precision=4))
print('tail(13:) sum:', sv[12:]**2.sum(), ' rel to sum g2^2:', sv[12:]**2.sum()/(g2*g2).sum())
sv2 = np.linalg.svd(W2, compute_uv=False)
print('sv(W2):', np.array2string(sv2, precision=4))
pa = np.sort(Phi(arg))
print('P(active) min..max:', pa[:4], pa[-4:])
print('const units (g1==0):', int((~pos).sum()))
print('v1 min/max:', v1.min(), v1.max(), ' v2 min/max:', v2.min(), v2.max())
print('|g2| min/max:', np.abs(g2).min(), np.abs(g2).max())
print('be1 min/max:', be1.min(), be1.max())
