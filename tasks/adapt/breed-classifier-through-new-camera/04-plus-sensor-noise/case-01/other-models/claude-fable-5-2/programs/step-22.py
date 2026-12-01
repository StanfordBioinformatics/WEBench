# WHY: add a finite-window PSE (power-spectrum-equalising) design for the v-domain conv1 filters (weights + camera equations + prior only), print analytic band-energy diagnostics, and build candidates
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=220)
add = r'''

def spectral(prior, Mo, N=128):
    S, H = L.prior_corr(prior['eta'], prior['omega0'], N=N, extra_sigma=prior.get('extra_sigma', 0.0))
    if Mo['mode'] == 'gamma_only': H = np.ones_like(H)
    S = S/S.mean()
    C = Mo['C']; Nv = np.diag(Mo['sn2'])
    A = H[:, :, None, None]*gM[None, None]
    Sp = S[:, :, None, None]*C[None, None]
    Qv = A @ Sp @ np.swapaxes(A, -1, -2) + Nv[None, None]
    return S, H, A, Sp, Qv

def pse_Q(prior, Mo, N=128, mode='pse'):
    """45x45 matrix Q with Q[(c,r),(c',r')] = Cov(p_hat(c,r), v(c',r')) for the ideal restoration p_hat (wiener or pse)."""
    S, H, A, Sp, Qv = spectral(prior, Mo, N)
    C = Mo['C']
    if mode == 'wiener':
        T = Sp @ np.swapaxes(A, -1, -2)
    else:
        ev, evec = np.linalg.eigh(Qv)
        Qh = (evec*np.sqrt(ev)[..., None, :]) @ np.swapaxes(evec, -1, -2)
        Qmh = (evec/np.sqrt(ev)[..., None, :]) @ np.swapaxes(evec, -1, -2)
        ec, vc = np.linalg.eigh(C); Ch = (vc*np.sqrt(ec)) @ vc.T; C32 = (vc*ec**1.5) @ vc.T
        Sph = np.sqrt(S)[:, :, None, None]*Ch[None, None]; Sp32 = (S**1.5)[:, :, None, None]*C32[None, None]
        Lm, sg, Rt = np.linalg.svd(Qmh @ A @ Sp32)
        Um = np.swapaxes(Rt, -1, -2) @ np.swapaxes(Lm, -1, -2)
        T = Sph @ Um @ Qh
    Tl = np.real(np.fft.ifft2(T, axes=(0, 1)))        # [N,N,3,3] lag domain
    pos = [(a, b) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2)]
    Q = np.zeros((45, 45))
    for i, (a, b) in enumerate(pos):
        for j, (c, d) in enumerate(pos):
            Q[i::15, j::15][:, :] = 0  # placeholder (overwritten below)
    for c in range(3):
        for cp in range(3):
            for i, (a, b) in enumerate(pos):
                for j, (a2, b2) in enumerate(pos):
                    Q[c*15+i, cp*15+j] = Tl[(a-a2) % N, (b-b2) % N, c, cp]
    return Q

def band_energy(prior, Mo, Kt, N=128, edges=(0.0, 0.8, 1.6, 2.4, 5.0)):
    """analytic band-wise response power of adapted v-domain filters Kt (on v) vs source filters K (on p), under the prior."""
    S, H, A, Sp, Qv = spectral(prior, Mo, N)
    K = L.SRC['conv1_w'].reshape(32, 3, 3, 5)
    w = 2*np.pi*np.fft.fftfreq(N); wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2 + wy**2)
    def ft(Kx):
        pad = np.zeros((32, 3, N, N)); 
        for a in range(3):
            for b in range(5):
                pad[:, :, (a-1) % N, (b-2) % N] = Kx[:, :, a, b]
        return np.fft.fft2(pad)                       # [32,3,N,N]
    Fk = ft(K); Ft = ft(Kt.reshape(32, 3, 3, 5))
    Ps = np.real(np.einsum('kchw,hwcd,kdhw->khw', Fk, Sp, np.conj(Fk)))
    Pa = np.real(np.einsum('kchw,hwcd,kdhw->khw', Ft, Qv, np.conj(Ft)))
    Pc = np.real(np.einsum('kchw,hwcd,kdhw->khw', Ft, A @ Sp, np.conj(Fk)))     # cross power adapted-vs-source
    out = []
    for i in range(len(edges)-1):
        m = (rad >= edges[i]) & (rad < edges[i+1])
        out.append((Ps[:, m].sum(1)/N**2, Pa[:, m].sum(1)/N**2, Pc[:, m].sum(1)/N**2))
    return out
'''
s = open('/work/camlib3.py').read()
if 'def pse_Q' not in s:
    s = s.replace("def vdesign(Mo, policy='mmse', c=0.0, K=None):", "def vdesign(Mo, policy='mmse', c=0.0, K=None, Gm=None):")
    s = s.replace("    Gm = Rpv @ np.linalg.inv(Rvv + 1e-9*np.eye(45))\n", "    Gm = Rpv @ np.linalg.inv(Rvv + 1e-9*np.eye(45)) if Gm is None else Gm\n")
    s = s + add
    open('/work/camlib3.py', 'w').write(s)
import importlib; importlib.reload(L3)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
Qw = L3.pse_Q(pr, Mf, mode='wiener'); print("check wiener Q == Rpv: max abs diff", np.abs(Qw - Mf['Rpv']).max(), " (scale", np.abs(Mf['Rpv']).max(), ")")
Qp = L3.pse_Q(pr, Mf, mode='pse')
Rinv = np.linalg.inv(Mf['Rvv'])
Gp = Qp @ Rinv
K = L.SRC['conv1_w'].reshape(32, 45)
# how much of the ideal PSE response variance is captured by the 3x5 window
varz = L3.var_(K, Mf['Rpp']); varproj = L3.var_(K @ Gp, Mf['Rvv'])
print("PSE window-projection variance fraction per unit:", varproj/varz)
designs = {'mmse': L3.vdesign(Mf, 'mmse'), 'vmac': L3.vdesign(Mf, 'vmac'), 'pse_raw': L3.vdesign(Mf, 'mmse', Gm=Gp), 'pse_vmac': L3.vdesign(Mf, 'vmac', Gm=Gp)}
print("pse_vmac a_ac:", designs['pse_vmac']['a_ac'], "\n a_dc:", designs['pse_vmac']['a_dc'])
for nm, De in designs.items():
    be = L3.band_energy(pr, Mf, De['Kt'])
    tot_s = sum(b[0] for b in be); 
    print("%-9s band power adapted/source (unit-summed):" % nm, [round(float(b[1].sum()/b[0].sum()), 3) for b in be],
          " band coherence^2:", [round(float((b[2].sum())**2/(b[0].sum()*b[1].sum())), 3) for b in be],
          " noise sd mean: %.3f" % np.sqrt(L3.var_(De['Kt'], Mf['Dn'])).mean(), " |Kt| mean: %.2f" % np.linalg.norm(De['Kt'], axis=1).mean())
print("source band power share:", [round(float(b[0].sum()/sum(x[0].sum() for x in be)), 3) for b in be])
for name, key in (('e_pse_cond', 'pse_vmac'),):
    De = designs[key]; al, be_ = L3.linearize(Mf, De, cond=True); Kp, bp = L3.assemble(Mf, De, al, be_)
    L.save_candidate('/work/%s.npz' % name, Kp, bp); print(name, "bias:", bp, "\n |Kp|:", np.linalg.norm(Kp, axis=1))
