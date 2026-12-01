# WHY: build the analytic (Gaussian-prior) linear-MMSE camera inversion for conv1 from weights + camera equations + assumed image prior; print per-filter recoverable-variance fractions (no network is run, no examples generated)
import numpy as np, os, textwrap
np.set_printoptions(precision=4, suppress=True, linewidth=220)
np.savez('/work/source.npz', **{k: np.asarray(v, dtype=np.float64) for k, v in W.items() if not k.startswith('cam_')})
np.savez('/work/cam.npz', **{k: np.asarray(v, dtype=np.float64) for k, v in W.items() if k.startswith('cam_')})

lib = r'''
import numpy as np
SRC = dict(np.load('/work/source.npz'))
CAM = dict(np.load('/work/cam.npz'))
M = CAM['cam_mix']; G = float(CAM['cam_gain'][0]); GAM = CAM['cam_gamma']; BL = CAM['cam_blur']; NZ = CAM['cam_noise']

def prior_corr(eta=2.0, omega0=2*np.pi/64, N=256, extra_sigma=0.0):
    """isotropic stationary prior: S(w) ~ (omega0^2+|w|^2)^(-eta/2) * exp(-extra_sigma^2 |w|^2); returns S grid and blur response H"""
    w = 2*np.pi*np.fft.fftfreq(N)
    wy, wx = np.meshgrid(w, w, indexing='ij')
    S = (omega0**2 + wx**2 + wy**2)**(-eta/2.0) * np.exp(-(extra_sigma**2)*(wx**2+wy**2))
    offs = np.arange(-5, 6)
    h1 = np.array([np.sum(BL*np.cos(o*offs)) for o in w])
    H = h1[:, None]*h1[None, :]
    return S, H

def lag_matrix(S, win=((-1, 0, 1), (-2, -1, 0, 1, 2)), norm=None):
    """15x15 matrix of correlation at lags between window positions, from spectrum S (unnormalised)."""
    N = S.shape[0]
    r = np.real(np.fft.ifft2(S))
    pos = [(a, b) for a in win[0] for b in win[1]]
    P = np.zeros((len(pos), len(pos)))
    for i, (a, b) in enumerate(pos):
        for j, (c, d) in enumerate(pos):
            P[i, j] = r[(a-c) % N, (b-d) % N]
    return P, r[0, 0]

def psi(xv, gam):
    # standardized forward response: 1 + x_y/2 = (1 + x_v/2)^gam
    s = np.clip(1.0 + xv/2.0, 0.0, 2.0)
    return 2.0*s**gam - 2.0

def channel_stats(mu_u, sd_u, c, lo=None, hi=None, ne=41, nu=2001):
    """u (standardized, channel c after mix/gain) ~ Gaussian censored to [lo,hi]; v = clip(u + noise); y = psi(v).
    returns kappa = Cov(y,u)/Var(u), mean_y, var_y, var_u(censored), mean_u(censored)"""
    z = np.linspace(-7, 7, nu); wz = np.exp(-0.5*z*z); wz /= wz.sum()
    u = mu_u + sd_u*z
    if lo is not None: u = np.clip(u, lo, hi)
    e, we = np.polynomial.hermite_e.hermegauss(ne); we = we/we.sum()
    U01 = 0.5 + 0.25*u                                   # u in [0,1] units
    sig = np.sqrt(NZ[0]**2 + NZ[1]**2*np.clip(U01, 0, 1))
    V01 = np.clip(U01[:, None] + e[None, :]*sig[:, None], 0.0, 1.0)
    xv = (V01 - 0.5)/0.25
    y = psi(xv, GAM[c])
    Wt = wz[:, None]*we[None, :]
    my = (Wt*y).sum(); mu = (wz*u).sum()
    vy = (Wt*(y-my)**2).sum(); vu = (wz*(u-mu)**2).sum()
    cyu = (Wt*(y-my)*(u-mu)[:, None]).sum()
    return cyu/vu, my, vy, vu, mu

def build(prior, verbose=False):
    """prior: dict(eta, omega0, extra_sigma, mean_p (3,), sd_p (3,), corr (3x3)). Returns dict with K', b', diagnostics."""
    S, H = prior_corr(prior['eta'], prior['omega0'], extra_sigma=prior.get('extra_sigma', 0.0))
    P0, v0 = lag_matrix(S); P1, _ = lag_matrix(S*H); P2, v2 = lag_matrix(S*H*H)
    P0, P1, P2 = P0/v0, P1/v0, P2/v0
    sd = np.asarray(prior['sd_p']); C = np.asarray(prior['corr'])*np.outer(sd, sd)
    mp = np.asarray(prior['mean_p'])
    gM = G*M
    Cu = gM @ C @ gM.T * (v2/v0)          # covariance of x_u (3x3) at lag 0
    mu = gM @ mp
    rows = M.sum(1)
    kap = np.zeros(3); my = np.zeros(3); D = np.zeros(3)
    for c in range(3):
        k, m_y, v_y, v_u, m_u = channel_stats(mu[c], np.sqrt(Cu[c, c]), c, lo=-2*G*rows[c], hi=2*G*rows[c])
        kap[c] = k; my[c] = m_y; D[c] = v_y - k*k*v_u
    Rpp = np.kron(C, P0)
    Rpy = np.kron(C @ gM.T @ np.diag(kap), P1)
    Ryy = np.kron(np.diag(kap) @ gM @ C @ gM.T @ np.diag(kap), P2) + np.kron(np.diag(D), np.eye(15))
    Gm = Rpy @ np.linalg.inv(Ryy)          # 45x45: K' = K Gm
    K = SRC['conv1_w'].reshape(32, 45)
    Kp = K @ Gm
    varz = np.einsum('ki,ij,kj->k', K, Rpp, K)
    vare = np.einsum('ki,ij,kj->k', Kp, Ryy, Kp)
    ones_p = np.repeat(mp, 15); ones_y = np.repeat(my, 15)
    b = SRC['conv1_b']
    muz = K @ ones_p + b                    # mean pre-activation of the source on interior windows
    bp = muz - Kp @ ones_y
    return dict(Kp=Kp, bp=bp, K=K, varz=varz, vare=vare, rho2=vare/varz, muz=muz, kap=kap, my=my, D=D, mu=mu, Cu=Cu,
                Gm=Gm, Rpp=Rpp, Rpy=Rpy, Ryy=Ryy, P0=P0, P1=P1, P2=P2, C=C, mp=mp)

def save_candidate(path, Kp, bp, extra=None):
    out = {k: np.array(v, dtype=np.float64) for k, v in SRC.items()}
    out['conv1_w'] = np.asarray(Kp, dtype=np.float64).reshape(32, 3, 3, 5)
    out['conv1_b'] = np.asarray(bp, dtype=np.float64)
    if extra:
        for k, v in extra.items(): out[k] = np.asarray(v, dtype=np.float64)
    np.savez(path, **out)

DEFAULT_PRIOR = dict(eta=2.5, omega0=2*np.pi/64, extra_sigma=0.0,
                     mean_p=(np.array([0.48, 0.45, 0.39])-0.5)/0.25, sd_p=np.array([0.26, 0.255, 0.26])/0.25,
                     corr=np.array([[1, 0.93, 0.82], [0.93, 1, 0.93], [0.82, 0.93, 1.0]]))
'''
open('/work/camlib.py', 'w').write(lib)
import sys; sys.path.insert(0, '/work')
import camlib as L
for eta in (2.0, 2.5, 3.0):
    pr = dict(L.DEFAULT_PRIOR); pr['eta'] = eta
    S, H = L.prior_corr(eta, pr['omega0'])
    r = np.real(np.fft.ifft2(S)); print("eta", eta, "prior corr at lags 1,2,4,8:", r[0, 1]/r[0, 0], r[0, 2]/r[0, 0], r[0, 4]/r[0, 0], r[0, 8]/r[0, 0])
    R = L.build(pr)
    print(" kappa", R['kap'], "gamma", L.GAM, "mean_y", R['my'], "resid var D", R['D'], "mean_u", R['mu'], "sd_u", np.sqrt(np.diag(R['Cu'])))
    print(" rho2 per filter:", R['rho2'])
    print(" sd z:", np.sqrt(R['varz']))
    print(" mean z:", R['muz'])
    print(" |K'|/|K|:", np.linalg.norm(R['Kp'], axis=1)/np.linalg.norm(R['K'], axis=1))
    print(" bias shift:", R['bp'] - L.SRC['conv1_b'])
