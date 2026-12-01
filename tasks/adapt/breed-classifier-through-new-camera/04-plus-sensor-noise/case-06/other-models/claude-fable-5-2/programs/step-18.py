# WHY: write further pre-stated candidates: A30 (lambda=0.3 + conditional linearisation), A30d/A10d (same + bias lowered to cancel the model-predicted noise rectification excess, sparse scale-mixture model), and a tone-only diagnostic candidate Tc (conditional linearisation, exact colour inverse, no deblurring) with blur-free/noise-free camera inputs
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L, synth as S
from scipy.stats import norm
from scipy.optimize import brentq
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W)
lin_c = L.linearise(W, mdl, cond=True)
def Psi(mu, v):
    sd = np.sqrt(v); return sd*norm.pdf(mu/sd) + mu*norm.cdf(mu/sd)
def delta_mm(mu, vs, vn, k=1.0, nq=200):
    # scale mixture: s^2 ~ Gamma(k, 1/k); solve E_s Psi(mu+d, s^2 vs + vn) = E_s Psi(mu, s^2 vs)
    from scipy.stats import gamma
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*vs, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*vs + vn).mean() - target
    return brentq(f, -10*np.sqrt(vn+vs)-abs(mu), 0.0)
txt = open('/work/camlib3.py').read()
if 'def Psi' not in txt:
    open('/work/camlib3.py','a').write('''
def Psi(mu, v):
    sd = np.sqrt(v); return sd*norm.pdf(mu/sd) + mu*norm.cdf(mu/sd)

def delta_mm(mu, vs, vn, k=1.0, nq=200):
    from scipy.stats import gamma
    from scipy.optimize import brentq
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*vs, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*vs + vn).mean() - target
    return brentq(f, -10*np.sqrt(vn+vs)-abs(mu), 0.0)
''')
for lam, tag in [(0.3, 'A30'), (0.1, 'A10')]:
    d = L.design(W, mdl, lam=lam, lin=lin_c)
    if tag == 'A30': L.save_cand(W, '/work/cand_A30.npz', conv1_w=d['w'], conv1_b=d['b'])
    dl = np.array([delta_mm(d['mu_z'][o], d['v_sig'][o], d['v_noise'][o], k=1.0) for o in range(32)])
    dg = np.array([delta_mm(d['mu_z'][o], d['v_sig'][o], d['v_noise'][o], k=1e4) for o in range(32)])
    L.save_cand(W, '/work/cand_%sd.npz' % tag, conv1_w=d['w'], conv1_b=d['b'] + dl)
    print(tag, "noise std per unit", np.sqrt(d['v_noise']))
    print(tag, "signal-part std   ", np.sqrt(d['v_sig']))
    print(tag, "delta (sparse k=1)", dl)
    print(tag, "delta (gaussian)  ", dg)
# tone-only diagnostic candidate with conditional linearisation
w = np.asarray(W['conv1_w']).reshape(32,3,15); b = np.asarray(W['conv1_b'])
Ginv = np.linalg.inv(mdl['G'])
q = np.einsum('ock,cd->odk', w, Ginv).reshape(32,45)
m = mdl['m_u'][mdl['chan']]
mu_z = b + w.sum(2) @ mdl['mu_p']
Wt = q/lin_c['abar']; bt = mu_z + (q*((lin_c['mX'] - m[None,:]) - lin_c['dY']/lin_c['abar'])).sum(1)
L.save_cand(W, '/work/cand_Tc.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
P = np.load('/work/photos.npy')
Ynb = np.array([S.camera(P[i], W, None, do_blur=False) for i in range(16)])
np.save('/work/in_camnb_0_16.npy', (Ynb-0.5)/0.25)
print("saved A30, A30d, A10d, Tc and inputs")
