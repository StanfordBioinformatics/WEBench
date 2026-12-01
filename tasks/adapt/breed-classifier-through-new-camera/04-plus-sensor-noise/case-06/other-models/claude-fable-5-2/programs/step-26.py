# WHY: write pre-stated candidates M4d, M16d (canonical-mode Wiener with incoherent-error weight 1/n_eff + mean-preserving bias) and U2d (band-wise unit coherent gain + mean-preserving bias); all from weights, prior and camera equations
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def canon' not in txt:
    open('/work/camlib3.py','a').write(r'''
def delta_mm3(mu, v_clean, v_sig, v_noise, k=1.0, nq=200):
    """Bias shift d with E_s Psi(mu+d, s^2 v_sig + v_noise) = E_s Psi(mu, s^2 v_clean), s^2 ~ Gamma(k,1/k)."""
    from scipy.stats import gamma
    from scipy.optimize import brentq
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*v_clean, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*v_sig + v_noise).mean() - target
    lo = -10*np.sqrt(v_noise+v_sig+v_clean)-abs(mu)
    return brentq(f, lo, -lo)

def _msqrt(C):
    e, V = np.linalg.eigh(C); e = np.maximum(e, 1e-12)
    return (V*np.sqrt(e)) @ V.T, (V/np.sqrt(e)) @ V.T

def canon(mdl):
    CPP = mdl['CPP']; CVV = mdl['CUU'] + np.diag(mdl['sn2'][mdl['chan']]); CPV = mdl['CUP'].T
    Ph, Pih = _msqrt(CPP); Vh, Vih = _msqrt(CVV)
    A, sv, Bt = np.linalg.svd(Pih @ CPV @ Vih)
    return dict(Ph=Ph, Vih=Vih, A=A, rho=np.clip(sv, 0, 1), Bt=Bt)

def q_modes(W, mdl, n_eff, cn=None):
    if cn is None: cn = canon(mdl)
    rho = cn['rho']; h = 1.0/(rho**2 + (1 - rho**2)/n_eff)
    R = cn['Ph'] @ (cn['A']*(rho*h)) @ cn['Bt'] @ cn['Vih']      # P_hat = R x_v
    w = np.asarray(W['conv1_w']).reshape(32,45)
    return w @ R

def q_twoband(W, mdl):
    w = np.asarray(W['conv1_w']).reshape(32,3,15)
    wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = w.reshape(32,45) - wdc
    CVV = mdl['CUU'] + np.diag(mdl['sn2'][mdl['chan']])
    out = np.zeros((32,45)); gs = []
    for part in (wdc, wac):
        q = np.linalg.solve(CVV, mdl['CUP'] @ part.T).T
        g = np.einsum('oi,io->o', q, mdl['CUP'] @ part.T)/np.einsum('oi,ij,oj->o', part, mdl['CPP'], part)
        out += q/g[:,None]; gs.append(g)
    return out, gs

def finish(W, mdl, q, lin, delta_k=1.0):
    """conv1 weights/bias from x_v-space filters q, per-tap gamma linearisation lin and optional mean-preserving bias shift."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q); v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)
    g = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2
    dl = np.zeros(32)
    if delta_k is not None:
        dl = np.array([delta_mm3(mu_z[o], sig_z[o]**2, v_sig[o], v_noise[o], k=delta_k) for o in range(32)])
    return dict(w=Wn.reshape(32,3,3,5), b=bn + dl, g=g, v_sig=v_sig, v_noise=v_noise, sig_z=sig_z, delta=dl)
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin_s = L.linearise2(W, mdl)
cn = L.canon(mdl)
print("canonical correlations rho_j (45):", cn['rho'])
q1 = L.q_modes(W, mdl, 1.0, cn); print("check n_eff=1 equals Wiener: max diff", np.abs(q1 - L.wiener_q(W, mdl, 1.0)).max())
for n_eff, tag in [(4.0, 'M4d'), (16.0, 'M16d')]:
    q = L.q_modes(W, mdl, n_eff, cn); d = L.finish(W, mdl, q, lin_s, delta_k=1.0)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'])
    sz2 = d['sig_z']**2
    print(tag, "coherent gain", d['g']); print(tag, "interference/sig2", (d['v_sig'] - d['g']**2*sz2)/sz2); print(tag, "noise/sig2", d['v_noise']/sz2); print(tag, "delta", d['delta'], "max|w|", np.abs(d['w']).max())
q2, gs = L.q_twoband(W, mdl); d = L.finish(W, mdl, q2, lin_s, delta_k=1.0)
L.save_cand(W, '/work/cand_U2d.npz', conv1_w=d['w'], conv1_b=d['b'])
sz2 = d['sig_z']**2
print("U2d band gains before unbiasing: DC", gs[0], "\n   AC", gs[1]); print("U2d coherent gain", d['g']); print("U2d interference/sig2", (d['v_sig'] - d['g']**2*sz2)/sz2); print("U2d noise/sig2", d['v_noise']/sz2); print("U2d delta", d['delta'], "max|w|", np.abs(d['w']).max())
