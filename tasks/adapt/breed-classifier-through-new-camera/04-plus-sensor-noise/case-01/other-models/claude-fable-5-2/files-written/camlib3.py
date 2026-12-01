
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L
from scipy.stats import norm
from scipy.optimize import brentq
gM = L.G*L.M
ROWS = L.M.sum(1)

def var_(A, R): return np.einsum('ki,ij,kj->k', A, R, A)
def relu_mean(mu, sd): return mu*norm.cdf(mu/sd) + sd*norm.pdf(mu/sd)

def model(prior, mode='full', noise_scale=1.0):
    S, H = L.prior_corr(prior['eta'], prior['omega0'], extra_sigma=prior.get('extra_sigma', 0.0))
    if mode == 'gamma_only': H = np.ones_like(H)
    P0, v0 = L.lag_matrix(S); P1, _ = L.lag_matrix(S*H); P2, _ = L.lag_matrix(S*H*H)
    P0, P1, P2 = P0/v0, P1/v0, P2/v0
    sd = np.asarray(prior['sd_p']); C = np.asarray(prior['corr'])*np.outer(sd, sd); mp = np.asarray(prior['mean_p'])
    mv = gM @ mp; ubar = 0.5 + 0.25*mv
    sn2 = (L.NZ[0]**2 + L.NZ[1]**2*ubar)/0.0625*noise_scale
    if mode == 'gamma_only': sn2 = sn2*0.0
    Rpp = np.kron(C, P0); Rpv = np.kron(C @ gM.T, P1)
    Rvs = np.kron(gM @ C @ gM.T, P2); Dn = np.kron(np.diag(sn2), np.eye(15))
    return dict(Rpp=Rpp, Rpv=Rpv, Rvv=Rvs + Dn, Rvs=Rvs, Dn=Dn, mp=mp, mv=mv, C=C, sn2=sn2, mode=mode)

def vdesign(Mo, policy='mmse', c=0.0, K=None, Gm=None):
    """v-domain linear filters Kt (32x45) acting on centred x_v, plus threshold shift theta."""
    K = L.SRC['conv1_w'].reshape(32, 45) if K is None else K
    b = L.SRC['conv1_b']
    Rpp, Rpv, Rvv, Dn = Mo['Rpp'], Mo['Rpv'], Mo['Rvv'], Mo['Dn']
    Gm = Rpv @ np.linalg.inv(Rvv + 1e-9*np.eye(45)) if Gm is None else Gm
    Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = K - Kdc
    Pdc, Pac = Kdc @ Gm, Kac @ Gm
    muz = K @ np.repeat(Mo['mp'], 15) + b; varz = var_(K, Rpp)
    if policy == 'mmse':
        a_dc = np.ones(32); a_ac = np.ones(32)
    elif policy == 'vm':
        a = np.sqrt(varz/var_(K @ Gm, Rvv)); a_dc = a; a_ac = a
    elif policy == 'vmac':
        vd = var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(var_(Pdc, Rvv), 1e-12)), 1.0)
        a_ac = np.sqrt(var_(Kac, Rpp)/var_(Pac, Rvv))
    Kt = a_dc[:, None]*Pdc + a_ac[:, None]*Pac
    theta = np.zeros(32); f = np.ones(32)
    if c > 0:   # coring: threshold shift c*noise_sd, whole-filter gain f restoring the Gaussian-model mean activation
        msrc = relu_mean(muz, np.sqrt(varz))
        for k in range(32):
            def gap(fk):
                w = fk*Kt[k]; return relu_mean(muz[k]-c*np.sqrt(w @ Dn @ w), np.sqrt(w @ Rvv @ w)) - msrc[k]
            f[k] = brentq(gap, 1.0, 20.0) if gap(1.0) < 0 else 1.0
        Kt = f[:, None]*Kt; theta = c*np.sqrt(var_(Kt, Dn))
    return dict(Kt=Kt, theta=theta, muz=muz, varz=varz, a_ac=a_ac, a_dc=a_dc, f=f, K=K)

def linearize(Mo, De, cond=True, nt=121, nh=41, zthr=0.0, own=False):
    """statistical linearisation v ~ alpha*y + beta for every (unit, window element), over the Gaussian prior
    (v censored to its feasible range), conditional on the source pre-activation z_k > zthr (cond=True) or unconditional."""
    K = De['K']; Rpp, Rpv, Rvv = Mo['Rpp'], Mo['Rpv'], Mo['Rvv']
    muz = De['muz']; sdz = np.sqrt(De['varz']); mvr = np.repeat(Mo['mv'], 15)
    cz = K @ Rpv                      # Cov(z_k, v_j)
    if own:                           # condition on the unit's own v-domain target response Kt.(v-mv)+muz-theta
        Kt = De['Kt']; cz = Kt @ Rvv; sdz = np.sqrt(var_(Kt, Rvv)); muz = De['muz'] - De['theta']
    sv2 = np.diag(Rvv)
    t = np.linspace(-6, 6, nt); wt = np.exp(-0.5*t*t); wt /= wt.sum()
    e, we = np.polynomial.hermite_e.hermegauss(nh); we = we/we.sum()
    lo = np.repeat(-2*L.G*ROWS, 15); hi = -lo; gam = np.repeat(L.GAM, 15)
    alpha = np.zeros((32, 45)); beta = np.zeros((32, 45))
    for k in range(32):
        z = muz[k] + sdz[k]*t
        w1 = wt*((z > zthr) if cond else 1.0)
        w1 = w1/w1.sum()
        cm = mvr[None, :] + np.outer(t, cz[k]/sdz[k])                     # [nt,45] conditional mean of v_j given z
        cs = np.sqrt(np.maximum(sv2 - (cz[k]/sdz[k])**2, 1e-12))          # [45]
        v = cm[:, :, None] + cs[None, :, None]*e[None, None, :]           # [nt,45,nh]
        v = np.clip(v, lo[None, :, None], hi[None, :, None])
        y = 2.0*(1.0 + v/2.0)**gam[None, :, None] - 2.0
        Wq = w1[:, None, None]*we[None, None, :]
        Ey = (Wq*y).sum((0, 2)); Ev = (Wq*v).sum((0, 2))
        cyy = (Wq*(y-Ey[None, :, None])**2).sum((0, 2)); cvy = (Wq*(y-Ey[None, :, None])*(v-Ev[None, :, None])).sum((0, 2))
        alpha[k] = cvy/cyy; beta[k] = Ev - alpha[k]*Ey
    return alpha, beta

def assemble(Mo, De, alpha, beta):
    Kt = De['Kt']; mvr = np.repeat(Mo['mv'], 15)
    Kp = Kt*alpha
    bp = De['muz'] - De['theta'] + (Kt*(beta - mvr[None, :])).sum(1)
    return Kp, bp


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


POS = [(a, b) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2)]
def _mask(miss_rows=(), miss_cols=()):
    m = np.array([0.0 if (a in miss_rows or b in miss_cols) else 1.0 for (a, b) in POS]); return np.tile(m, 3)
CASES = {'interior': (_mask(), 930), 'top': (_mask(miss_rows=(-1,)), 30), 'left': (_mask(miss_cols=(-2, -1)), 31), 'right': (_mask(miss_cols=(2,)), 31),
         'topleft': (_mask((-1,), (-2, -1)), 1), 'topright': (_mask((-1,), (2,)), 1)}

def pse_Q2(prior, Mo, N=128, mode='pse', gains=None, centers=(0.4, 1.2, 2.0, 2.8)):
    """as pse_Q, with an optional radial gain profile (linear interpolation of gains at band centres) on the target restoration."""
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
        T = Sph @ (np.swapaxes(Rt, -1, -2) @ np.swapaxes(Lm, -1, -2)) @ Qh
    if gains is not None:
        w = 2*np.pi*np.fft.fftfreq(N); wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2 + wy**2)
        T = T*np.interp(rad, centers, gains)[:, :, None, None]
    Tl = np.real(np.fft.ifft2(T, axes=(0, 1)))
    Q = np.zeros((45, 45))
    for c in range(3):
        for cp in range(3):
            for i, (a, b) in enumerate(POS):
                for j, (a2, b2) in enumerate(POS):
                    Q[c*15+i, cp*15+j] = Tl[(a-a2) % N, (b-b2) % N, c, cp]
    return Q

def solve_avg(Kin, Q, Rvv, boost=4.0):
    """position-averaged normal equations over interior + zero-padded border windows (border weights boosted)."""
    tot = sum((cnt if cn == 'interior' else boost*cnt) for cn, (m, cnt) in CASES.items())
    num = np.zeros((Kin.shape[0], 45)); den = np.zeros((45, 45))
    for cn, (m, cnt) in CASES.items():
        w = (cnt if cn == 'interior' else boost*cnt)/tot
        num += w*((Kin*m) @ Q)*m; den += w*(Rvv*np.outer(m, m))
    return num @ np.linalg.inv(den)

def vdesign2(prior, Mo, mode='pse', boost=4.0, band_eq=0, damp=0.5, centers=None, verbose=False):
    """border-aware windowed design (pse or wiener target) with DC/AC variance matching; optional band-power equalisation iterations."""
    K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
    Rpp, Rvv = Mo['Rpp'], Mo['Rvv']
    Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = K - Kdc
    centers = (0.4, 1.2, 2.0, 2.8) if centers is None else centers
    edges = [0.0] + [0.5*(centers[i]+centers[i+1]) for i in range(len(centers)-1)] + [5.0]
    gains = np.ones(len(centers))
    for it in range(band_eq + 1):
        Q = pse_Q2(prior, Mo, mode=mode, gains=(None if band_eq == 0 else gains), centers=centers)
        Pdc = solve_avg(Kdc, Q, Rvv, boost); Pac = solve_avg(Kac, Q, Rvv, boost)
        if mode == 'pse':
            vd = var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(var_(Pdc, Rvv), 1e-12)), 1.0)
            a_ac = np.sqrt(var_(Kac, Rpp)/var_(Pac, Rvv))
        else:
            a_dc = np.ones(32); a_ac = np.ones(32)
        Kt = a_dc[:, None]*Pdc + a_ac[:, None]*Pac
        be = band_energy(prior, Mo, Kt, edges=edges)
        ratio = np.array([float(x[1].sum()/x[0].sum()) for x in be])
        if verbose: print("  it", it, "gains", np.round(gains, 3), "band power ratio", np.round(ratio, 3), "mean a_ac %.3f" % a_ac.mean())
        if it < band_eq: gains = gains*ratio**(-damp)
    muz = K @ np.repeat(Mo['mp'], 15) + b
    return dict(Kt=Kt, theta=np.zeros(32), muz=muz, varz=var_(K, Rpp), a_ac=a_ac, a_dc=a_dc, K=K, gains=gains, ratio=ratio)

def border_report(Mo, Kt):
    K = L.SRC['conv1_w'].reshape(32, 45); out = {}
    for cn, (m, cnt) in CASES.items():
        Km = K*m; Ktm = Kt*m
        e = var_(Ktm, Mo['Rvv']) - 2*np.einsum('ki,ij,kj->k', Km, Mo['Rpv'], Ktm) + var_(Km, Mo['Rpp'])
        out[cn] = (float((e/var_(Km, Mo['Rpp'])).mean()), float((var_(Ktm, Mo['Rvv'])/var_(Km, Mo['Rpp'])).mean()))
    return out


def linearize_w(Mo, De, cond=True, nt=121, nh=41, power=2.0, own=False):
    """as linearize, but every quadrature point is additionally weighted by (equivalent grey photo level)^power:
    the gain for texture/edge (AC) content when contrast is proportional to local brightness."""
    K = De['K']; Rpp, Rpv, Rvv = Mo['Rpp'], Mo['Rpv'], Mo['Rvv']
    muz = De['muz']; sdz = np.sqrt(De['varz']); mvr = np.repeat(Mo['mv'], 15)
    cz = K @ Rpv
    if own:
        Kt = De['Kt']; cz = Kt @ Rvv; sdz = np.sqrt(var_(Kt, Rvv)); muz = De['muz'] - De['theta']
    sv2 = np.diag(Rvv)
    t = np.linspace(-6, 6, nt); wt = np.exp(-0.5*t*t); wt /= wt.sum()
    e, we = np.polynomial.hermite_e.hermegauss(nh); we = we/we.sum()
    lo = np.repeat(-2*L.G*ROWS, 15); hi = -lo; gam = np.repeat(L.GAM, 15); grc = np.repeat(L.G*ROWS, 15)
    alpha = np.zeros((32, 45)); beta = np.zeros((32, 45))
    for k in range(32):
        z = muz[k] + sdz[k]*t
        w1 = wt*((z > 0.0) if cond else 1.0)
        cm = mvr[None, :] + np.outer(t, cz[k]/sdz[k])
        cs = np.sqrt(np.maximum(sv2 - (cz[k]/sdz[k])**2, 1e-12))
        v = cm[:, :, None] + cs[None, :, None]*e[None, None, :]
        v = np.clip(v, lo[None, :, None], hi[None, :, None])
        y = 2.0*(1.0 + v/2.0)**gam[None, :, None] - 2.0
        mlev = np.clip(0.5 + 0.25*v/grc[None, :, None], 0.02, 1.0)
        Wq = w1[:, None, None]*we[None, None, :]*mlev**power
        Wq = Wq/Wq.sum((0, 2), keepdims=True)
        Ey = (Wq*y).sum((0, 2)); Ev = (Wq*v).sum((0, 2))
        cyy = (Wq*(y-Ey[None, :, None])**2).sum((0, 2)); cvy = (Wq*(y-Ey[None, :, None])*(v-Ev[None, :, None])).sum((0, 2))
        alpha[k] = cvy/cyy; beta[k] = Ev - alpha[k]*Ey
    return alpha, beta

def assemble2(Mo, De, a1, b1, a2, b2):
    """DC part of each v-domain filter uses fit 1 (tone), AC part uses fit 2 (energy-weighted gain)."""
    Kt = De['Kt']; mvr = np.repeat(Mo['mv'], 15)
    Kdc = np.repeat(Kt.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = Kt - Kdc
    Kp = Kdc*a1 + Kac*a2
    bp = De['muz'] - De['theta'] + (Kdc*(b1 - mvr[None, :])).sum(1) + (Kac*(b2 - mvr[None, :])).sum(1)
    return Kp, bp


def linearize_sn(Mo, De, nu, cond=True, nt=121, nh=41, power=2.0, own=True):
    """statistical linearisation with per-unit weights (1-nu_k)*m^power/E[m^power] + nu_k*sigma_v^2/E[sigma_v^2] (signal + sensor-noise energy)."""
    K = De['K']; Rpp, Rpv, Rvv = Mo['Rpp'], Mo['Rpv'], Mo['Rvv']
    muz = De['muz']; sdz = np.sqrt(De['varz']); mvr = np.repeat(Mo['mv'], 15)
    cz = K @ Rpv
    if own:
        Kt = De['Kt']; cz = Kt @ Rvv; sdz = np.sqrt(var_(Kt, Rvv)); muz = De['muz'] - De['theta']
    sv2 = np.diag(Rvv)
    t = np.linspace(-6, 6, nt); wt = np.exp(-0.5*t*t); wt /= wt.sum()
    e, we = np.polynomial.hermite_e.hermegauss(nh); we = we/we.sum()
    lo = np.repeat(-2*L.G*ROWS, 15); hi = -lo; gam = np.repeat(L.GAM, 15); grc = np.repeat(L.G*ROWS, 15)
    alpha = np.zeros((32, 45)); beta = np.zeros((32, 45))
    for k in range(32):
        z = muz[k] + sdz[k]*t
        w1 = wt*((z > 0.0) if cond else 1.0)
        cm = mvr[None, :] + np.outer(t, cz[k]/sdz[k])
        cs = np.sqrt(np.maximum(sv2 - (cz[k]/sdz[k])**2, 1e-12))
        v = cm[:, :, None] + cs[None, :, None]*e[None, None, :]
        v = np.clip(v, lo[None, :, None], hi[None, :, None])
        y = 2.0*(1.0 + v/2.0)**gam[None, :, None] - 2.0
        mlev = np.clip(0.5 + 0.25*v/grc[None, :, None], 0.02, 1.0)**power
        sig2 = L.NZ[0]**2 + L.NZ[1]**2*np.clip(0.5 + 0.25*v, 0.0, 1.0)
        W0 = w1[:, None, None]*we[None, None, :]; W0 = W0/W0.sum((0, 2), keepdims=True)
        wgt = (1.0-nu[k])*mlev/(W0*mlev).sum((0, 2), keepdims=True) + nu[k]*sig2/(W0*sig2).sum((0, 2), keepdims=True)
        Wq = W0*wgt; Wq = Wq/Wq.sum((0, 2), keepdims=True)
        Ey = (Wq*y).sum((0, 2)); Ev = (Wq*v).sum((0, 2))
        cyy = (Wq*(y-Ey[None, :, None])**2).sum((0, 2)); cvy = (Wq*(y-Ey[None, :, None])*(v-Ev[None, :, None])).sum((0, 2))
        alpha[k] = cvy/cyy; beta[k] = Ev - alpha[k]*Ey
    return alpha, beta
