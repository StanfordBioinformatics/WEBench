
import numpy as np
from math import erf, sqrt, pi
from camlib import rho_table, colour_cov, gamma_fwd
from scipy.stats import norm

NAMES = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']

def save_cand(W, path, **repl):
    d = {k: np.array(W[k], dtype=np.float64) for k in NAMES}
    for k,v in repl.items():
        assert d[k].shape == np.asarray(v).shape, (k, d[k].shape, np.asarray(v).shape)
        d[k] = np.array(v, dtype=np.float64)
    assert all(np.isfinite(v).all() and np.abs(v).max() <= 1e6 for v in d.values())
    np.savez(path, **d)

def model(W, alpha=2.75, f0=1/64, aa=True, scale_var=1.0, mu_p=(-0.09,-0.22,-0.42)):
    M = np.asarray(W['cam_mix']); gain = float(np.asarray(W['cam_gain'])[0])
    gam = np.asarray(W['cam_gamma']); kb = np.asarray(W['cam_blur']); n0, n1 = np.asarray(W['cam_noise'])
    G = gain*M
    r = rho_table(alpha, f0, aa); N = r.shape[0]
    Ccol = colour_cov(scale_var); mu_p = np.asarray(mu_p, float)
    ypos = [(dy,dx) for dy in (-1,0,1) for dx in (-2,-1,0,1,2)]
    ppos = [(py,px) for py in range(-6,7) for px in range(-7,8)]
    pa = np.array(ppos)
    Rext = r[(pa[:,None,0]-pa[None,:,0]) % N, (pa[:,None,1]-pa[None,:,1]) % N]
    Bext = np.zeros((15, len(ppos)))
    for i,(dy,dx) in enumerate(ypos):
        for j,(py,px) in enumerate(ppos):
            a, b = py-dy, px-dx
            if abs(a)<=5 and abs(b)<=5: Bext[i,j] = kb[a+5]*kb[b+5]
    win = [ppos.index(q) for q in ypos]
    BR = Bext @ Rext; BRB = BR @ Bext.T; GC = G @ Ccol
    CUU = np.kron(GC @ G.T, BRB); CUP = np.kron(GC, BR[:, win]); CPP = np.kron(Ccol, Rext[np.ix_(win, win)])
    m_u = G @ mu_p
    sn2 = 16.0*(n0**2 + n1**2*(0.5 + 0.25*m_u))
    chan = np.repeat(np.arange(3), 15)
    return dict(G=G, gam=gam, kb=kb, n0=n0, n1=n1, Ccol=Ccol, mu_p=mu_p, m_u=m_u, sn2=sn2, chan=chan, CUU=CUU, CUP=CUP, CPP=CPP, r=r,
                lim=2.0*G.sum(1))

def unit_stats(W, mdl):
    w = np.asarray(W['conv1_w']).reshape(32,45); b = np.asarray(W['conv1_b'])
    mu_z = b + w.reshape(32,3,15).sum(2) @ mdl['mu_p']
    sig_z = np.sqrt(np.einsum('oi,ij,oj->o', w, mdl['CPP'], w))
    return w, b, mu_z, sig_z

def linearise(W, mdl, cond=True, ngrid=1201):
    """Per (unit, tap) affine linearisation of the gamma curve y=g(x_v): returns abar, dY (mean y), mX (mean x_v) under the
    Gaussian-model distribution of x_v at the tap (conditional on the unit being active if cond)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    if cond:
        tau = -mu_z/sig_z
        lamM = norm.pdf(tau)/norm.sf(tau)
        rho = (mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:])
        mA = m[None,:] + rho*s[None,:]*lamM[:,None]
        vA = s2[None,:]*(1 - rho**2*(lamM*(lamM - tau))[:,None])
    else:
        rho = np.zeros((32,45)); mA = np.tile(m, (32,1)); vA = np.tile(s2, (32,1))
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-2.0, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        pdf = np.exp(-0.5*(xs[None,None,:] - mA[:,ks,None])**2/vA[:,ks,None]); pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        abar[:,ks] = CXY/VX; dY[:,ks] = EY; mX[:,ks] = EX
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, mA=mA, vA=vA)

def wiener_q(W, mdl, lam):
    w = np.asarray(W['conv1_w']).reshape(32,45)
    CVV = mdl['CUU'] + lam*np.diag(mdl['sn2'][mdl['chan']])
    return np.linalg.solve(CVV, mdl['CUP'] @ w.T).T

def design(W, mdl, lam=1.0, cond=False, lin=None):
    """conv1 weights/bias: unit o reads sum_k q_ok * xtilde_v,k with xtilde_v,k = mX + (y_k - dY)/abar (per-tap affine inverse of gamma)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    q = wiener_q(W, mdl, lam)
    if lin is None: lin = linearise(W, mdl, cond=cond)
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    sig_dist = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q) - 2*np.einsum('oi,io->o', q, mdl['CUP'] @ w.T) + sig_z**2   # signal distortion variance
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q)       # variance of the signal part of the estimate
    v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)   # true noise variance in the estimate
    return dict(w=Wn.reshape(32,3,3,5), b=bn, q=q, lin=lin, dist=sig_dist, v_sig=v_sig, v_noise=v_noise, sig_z=sig_z, mu_z=mu_z)

def Psi(mu, v):
    sd = np.sqrt(v); return sd*norm.pdf(mu/sd) + mu*norm.cdf(mu/sd)

def delta_mm(mu, vs, vn, k=1.0, nq=200):
    from scipy.stats import gamma
    from scipy.optimize import brentq
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*vs, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*vs + vn).mean() - target
    return brentq(f, -10*np.sqrt(vn+vs)-abs(mu), 0.0)

def linearise2(W, mdl, ngrid=1201, base_var='blur'):
    """Exact Gaussian-model conditional density of x_v at a tap given the unit is active: p(x) ~ N(x;m,s^2) * Phi((rho*(x-m)/s - tau)/sqrt(1-rho^2))."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = (mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:])
    rho = np.clip(rho, -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-2.0, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        abar[:,ks] = CXY/VX; dY[:,ks] = EY; mX[:,ks] = EX
    return dict(abar=abar, dY=dY, mX=mX, rho=rho)

def delta_mm2(mu, v_coh, v_int, v_noise, k=1.0, nq=200):
    """Bias shift d with E_s Psi(mu+d, s^2 (v_coh+v_int) + v_noise) = E_s Psi(mu, s^2 v_coh), s^2 ~ Gamma(k,1/k) (k large = Gaussian)."""
    from scipy.stats import gamma
    from scipy.optimize import brentq
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*v_coh, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*(v_coh+v_int) + v_noise).mean() - target
    lo = -10*np.sqrt(v_noise+v_coh+v_int)-abs(mu)
    return brentq(f, lo, -lo)

def design_u(W, mdl, lin, lam=1.0, unbias=True, delta_k=None):
    """Wiener shape with noise weight lam, rescaled to unit coherent gain (E[zhat|z]=z under the model) if unbias; optional mean-preserving bias shift."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    q = wiener_q(W, mdl, lam)
    g = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2        # coherent gain Cov(zhat,z)/Var(z)
    if unbias: q = q/g[:,None]
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q); v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)
    g2 = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2
    v_int = np.maximum(v_sig - g2**2*sig_z**2, 0.0)
    dl = np.zeros(32)
    if delta_k is not None:
        dl = np.array([delta_mm2(mu_z[o], sig_z[o]**2, v_int[o], v_noise[o], k=delta_k) for o in range(32)])
    return dict(w=Wn.reshape(32,3,3,5), b=bn + dl, q=q, g=g, g_after=g2, v_sig=v_sig, v_noise=v_noise, v_int=v_int, sig_z=sig_z, mu_z=mu_z, delta=dl)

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

def linearise3(W, mdl, eps=0.25, ngrid=1201, bias_shift=None):
    """Activity-conditional linearisation with base pixel marginal (1-eps) N(m,s^2) + eps Uniform(range); P(active|x) from the linear-Gaussian model."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if bias_shift is not None: mu_z = mu_z + bias_shift
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-2.0, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        base = np.exp(-0.5*t**2); base = base/base.sum(-1, keepdims=True)
        base = (1-eps)*base + eps/ngrid
        pdf = base*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        abar[:,ks] = CXY/VX; dY[:,ks] = EY; mX[:,ks] = EX
    return dict(abar=abar, dY=dY, mX=mX, rho=rho)

def q_twoband_n(W, mdl, n_eff=None):
    """Band-wise (per-channel DC part / AC part) Wiener filters rescaled by 1/(g+(1-g)/n_eff); n_eff=None -> unit coherent gain."""
    w = np.asarray(W['conv1_w']).reshape(32,3,15)
    wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = w.reshape(32,45) - wdc
    CVV = mdl['CUU'] + np.diag(mdl['sn2'][mdl['chan']])
    out = np.zeros((32,45))
    for part in (wdc, wac):
        q = np.linalg.solve(CVV, mdl['CUP'] @ part.T).T
        g = np.einsum('oi,io->o', q, mdl['CUP'] @ part.T)/np.einsum('oi,ij,oj->o', part, mdl['CPP'], part)
        k = 1.0/g if n_eff is None else 1.0/(g + (1-g)/n_eff)
        out += q*k[:,None]
    return out

def linearise4(W, mdl, ngrid=1201, bias_shift=None):
    """As linearise2 (exact Gaussian-model activity-conditional density) and also returns eps2 = relative variance of the local gamma slope g'(x)/abar."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if bias_shift is not None: mu_z = mu_z + bias_shift
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45)); eps2 = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-1.98, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        gp = mdl['gam'][c]*(1 + xs/2)**(mdl['gam'][c]-1)
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        a = CXY/VX
        abar[:,ks] = a; dY[:,ks] = EY; mX[:,ks] = EX
        eps2[:,ks] = (pdf*(gp[None,None,:] - a[...,None])**2).sum(-1)/a**2
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, eps2=eps2)

def cov_E(CUU, eps):
    """Covariance of the signal-proportional gain error: (D_eps Hc) CUU (Hc D_eps), Hc = per-channel centring over the 15 taps, common gain fluctuation."""
    H = np.kron(np.eye(3), np.eye(15) - np.ones((15,15))/15.0)
    A = eps[:,None]*H
    return A @ CUU @ A.T

def q_general(W, mdl, lin=None, use_E=False, n_eff=1.0, twoband=True, CUU=None, CUP=None, noise=True):
    """Per-unit Wiener filters in x_v space with optional gain-error covariance; band-wise rescaling by 1/(g+(1-g)/n_eff) (n_eff=None -> unit coherent gain, 1 -> MMSE)."""
    w = np.asarray(W['conv1_w']).reshape(32,3,15)
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    N = np.diag(mdl['sn2'][mdl['chan']]) if noise else np.zeros((45,45))
    wf = w.reshape(32,45)
    wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = wf - wdc
    out = np.zeros((32,45)); vE = np.zeros(32)
    for o in range(32):
        CE = cov_E(CUU, np.sqrt(lin['eps2'][o])) if use_E else np.zeros((45,45))
        CVV = CUU + CE + N
        parts = (wdc[o], wac[o]) if twoband else (wf[o],)
        for part in parts:
            q = np.linalg.solve(CVV, CUP @ part)
            g = (q @ CUP @ part)/(part @ mdl['CPP'] @ part)
            k = 1.0/g if n_eff is None else 1.0/(g + (1-g)/n_eff)
            out[o] += q*k
        vE[o] = out[o] @ CE @ out[o]
    return out, vE

def finish2(W, mdl, q, lin, vE=None, delta_k=1.0):
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q) + (0 if vE is None else vE)
    v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)
    g = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2
    dl = np.zeros(32)
    if delta_k is not None:
        dl = np.array([delta_mm3(mu_z[o], sig_z[o]**2, v_sig[o], v_noise[o], k=delta_k) for o in range(32)])
    return dict(w=Wn.reshape(32,3,3,5), b=bn + dl, g=g, v_sig=v_sig, v_noise=v_noise, sig_z=sig_z, delta=dl)

def linearise5(W, mdl, ngrid=1201):
    """linearise2 plus sR = rms residual (in x_v units) of the per-tap affine inverse x~ = mX + (g(x)-dY)/abar under the conditional density."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45)); sR = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-1.98, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        a = CXY/VX
        res = EX[...,None] + (gy[None,None,:] - EY[...,None])/a[...,None] - xs[None,None,:]
        abar[:,ks] = a; dY[:,ks] = EY; mX[:,ks] = EX; sR[:,ks] = np.sqrt((pdf*res**2).sum(-1))
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, sR=sR)

def cov_R(CUU, sR):
    sd = np.sqrt(np.diag(CUU)); corr = CUU/np.outer(sd, sd)
    return np.outer(sR, sR)*corr**2

def q_modes_unit(W, mdl, n_eff, sR=None):
    """Per-unit canonical-mode Wiener filter with incoherent weight 1/n_eff; disturbance covariance = sensor noise + (optional) gamma-fit residual cov_R."""
    w = np.asarray(W['conv1_w']).reshape(32,45)
    CPP = mdl['CPP']; CPV = mdl['CUP'].T; N = np.diag(mdl['sn2'][mdl['chan']])
    Ph, Pih = _msqrt(CPP)
    out = np.zeros((32,45)); vR = np.zeros(32)
    for o in range(32):
        CR = cov_R(mdl['CUU'], sR[o]) if sR is not None else np.zeros((45,45))
        Vh, Vih = _msqrt(mdl['CUU'] + CR + N)
        A, sv, Bt = np.linalg.svd(Pih @ CPV @ Vih)
        rho = np.clip(sv, 0, 1); h = 1.0/(rho**2 + (1 - rho**2)/n_eff)
        R = Ph @ (A*(rho*h)) @ Bt @ Vih
        out[o] = w[o] @ R
        vR[o] = out[o] @ CR @ out[o]
    return out, vR

def tone_comp(W, mdl, lin, q, CUU=None, CUP=None, ngrid=401, ridge=1.0, mu_shift=None):
    """Returns A (32x32), a0 (32): predicted mean rectified tone error of unit o given local luminance ~ a0[o] + sum_j A[o,j] f_j."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if mu_shift is not None: mu_z = mu_z + mu_shift
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    chan = mdl['chan']; kc = 15 + 7                      # centre green tap
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg                                  # regression of each tap value on the centre green value
    m = mdl['m_u'][chan]
    xk = m[None,:] + gam_k[None,:]*(t[:,None]-mg)         # (ngrid,45) conditional mean tap values
    lim_k = mdl['lim'][chan]; xk = np.clip(xk, -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)     # (ngrid,45)
    # per-unit error of the affine inverse at the conditional-mean tap values
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]   # (ngrid,32,45)
    dz = np.einsum('tok,ok->to', e, q)                    # (ngrid,32)
    c = (CUP @ w.T)[kc,:]/vg                              # (32,) regression of z_o on centre green
    sd = np.sqrt(np.maximum(sig_z**2 - c**2*vg, 1e-9))
    mu_t = mu_z[None,:] + c[None,:]*(t[:,None]-mg)        # (ngrid,32)
    P = norm.cdf(mu_t/sd[None,:])
    T = P*dz
    r = mu_t/sd[None,:]
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = F - Fm[None,:]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc + ridge*np.diag((pt[:,None]*V).sum(0))
    CFT = (Fc*pt[:,None]).T @ Tc_                         # (32 j, 32 o)
    A = np.linalg.solve(CF, CFT).T                        # (o, j)
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ A.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)), t=t, T=T, dz=dz, P=P)

def apply_comp(W, A, a0):
    V = np.asarray(W['conv2_w']); b2 = np.asarray(W['conv2_b'])
    Vn = V - np.einsum('qoyx,oj->qjyx', V, A)
    bn = b2 - np.einsum('qoyx,o->q', V, a0)
    return Vn, bn

def tone_comp2(W, mdl, lin, q, delta, noise_term=False, ngrid=401, ridge=1.0, k_gsm=1.0):
    """Full-pipeline version: statistics of the estimated units (signal part + sensor noise); optional luminance-dependent noise-rectification term."""
    from scipy.stats import gamma as gdist
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    CUU = mdl['CUU']; chan = mdl['chan']; kc = 15 + 7
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg; m = mdl['m_u'][chan]
    lim_k = mdl['lim'][chan]
    xk = np.clip(m[None,:] + gam_k[None,:]*(t[:,None]-mg), -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]
    dz = np.einsum('tok,ok->to', e, q)
    c = (q @ CUU)[:,kc]/vg
    v_sig = np.einsum('oi,ij,oj->o', q, CUU, q); sn2k = mdl['sn2'][chan]
    v_n = (q**2*sn2k[None,:]).sum(1)
    vs_c = np.maximum(v_sig - c**2*vg, 1e-9)              # conditional signal variance of the estimate given t
    sd = np.sqrt(vs_c + v_n)
    mu_t = (mu_z + delta)[None,:] + c[None,:]*(t[:,None]-mg)
    r = mu_t/sd[None,:]
    P = norm.cdf(r)
    T = P*dz
    if noise_term:
        gp = np.stack([mdl['gam'][chan[k]]*(1 + xk[:,k]/2)**(mdl['gam'][chan[k]]-1) for k in range(45)], 1)     # local gamma slope (ngrid,45)
        sn2_t = 16.0*(mdl['n0']**2 + mdl['n1']**2*(0.5 + 0.25*xk))                                               # (ngrid,45)
        vn_t = np.einsum('ok,tok->to', q**2, sn2_t[:,None,:]*(gp[:,None,:]/lin['abar'][None,:,:])**2)           # (ngrid,32)
        qs = gdist.ppf((np.arange(60)+0.5)/60, k_gsm, scale=1.0/k_gsm)
        Rn = np.zeros_like(T)
        for s2 in qs:
            Rn += Psi(mu_t, s2*vs_c[None,:] + vn_t) - Psi(mu_t, s2*vs_c[None,:] + v_n[None,:])
        Rn /= len(qs)
        T = T + Rn
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = F - Fm[None,:]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc + ridge*np.diag((pt[:,None]*V).sum(0))
    A = np.linalg.solve(CF, (Fc*pt[:,None]).T @ Tc_).T
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ A.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)), t=t, T=T)

def tone_comp3(W, mdl, lin, q, CUU=None, CUP=None, delta=None, est_stats=False, rho2_min=0.5, ngrid=401, ridge=1.0, abs_ridge=0.02):
    """Tone-residual compensation with a restricted luminance-pure channel basis. est_stats: use statistics of the estimated units (q, CUU, sensor noise)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    chan = mdl['chan']; kc = 15 + 7
    vg = CUU[kc,kc]; sg = np.sqrt(vg); mg = mdl['m_u'][1]
    t = np.linspace(-mdl['lim'][1], mdl['lim'][1], ngrid)
    pt = np.exp(-0.5*((t-mg)/sg)**2); pt /= pt.sum()
    gam_k = CUU[:,kc]/vg; m = mdl['m_u'][chan]; lim_k = mdl['lim'][chan]
    xk = np.clip(m[None,:] + gam_k[None,:]*(t[:,None]-mg), -lim_k[None,:], lim_k[None,:])
    gy = np.stack([gamma_fwd(xk[:,k], mdl['gam'][chan[k]]) for k in range(45)], 1)
    e = lin['mX'][None,:,:] + (gy[:,None,:] - lin['dY'][None,:,:])/lin['abar'][None,:,:] - xk[:,None,:]
    dz = np.einsum('tok,ok->to', e, q)
    if est_stats:
        c = (q @ CUU)[:,kc]/vg
        vtot = np.einsum('oi,ij,oj->o', q, CUU, q) + (q**2*mdl['sn2'][chan][None,:]).sum(1)
        mu0 = mu_z + (0 if delta is None else delta)
    else:
        c = (CUP @ w.T)[kc,:]/vg; vtot = sig_z**2; mu0 = mu_z
    sd = np.sqrt(np.maximum(vtot - c**2*vg, 1e-9))
    rho2 = c**2*vg/vtot
    mu_t = mu0[None,:] + c[None,:]*(t[:,None]-mg)
    r = mu_t/sd[None,:]
    T = norm.cdf(r)*dz
    F = sd[None,:]*norm.pdf(r) + mu_t*norm.cdf(r)
    V = (mu_t**2 + sd[None,:]**2)*norm.cdf(r) + mu_t*sd[None,:]*norm.pdf(r) - F**2
    J = np.where(rho2 >= rho2_min)[0]
    Fm = (pt[:,None]*F).sum(0); Tm = (pt[:,None]*T).sum(0)
    Fc = (F - Fm[None,:])[:,J]; Tc_ = T - Tm[None,:]
    CF = (Fc*pt[:,None]).T @ Fc
    CF = CF + ridge*np.diag((pt[:,None]*V[:,J]).sum(0)) + abs_ridge*np.mean(np.diag(CF))*np.eye(len(J))
    AJ = np.linalg.solve(CF, (Fc*pt[:,None]).T @ Tc_).T          # (32, |J|)
    A = np.zeros((32,32)); A[:,J] = AJ
    a0 = Tm - A @ Fm
    resid = Tc_ - Fc @ AJ.T
    r2 = 1 - (pt[:,None]*resid**2).sum(0)/np.maximum((pt[:,None]*Tc_**2).sum(0), 1e-12)
    return dict(A=A, a0=a0, r2=r2, J=J, rho2=rho2, Trms=np.sqrt((pt[:,None]*T**2).sum(0)))

def linearise6(W, mdl, shift=0.0, ngrid=1201):
    """linearise5 with the conditioning event z > shift*sigma_z (shift=0 reproduces linearise5)."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z + shift
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45)); sR = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-1.98, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        a = CXY/VX
        res = EX[...,None] + (gy[None,None,:] - EY[...,None])/a[...,None] - xs[None,None,:]
        abar[:,ks] = a; dY[:,ks] = EY; mX[:,ks] = EX; sR[:,ks] = np.sqrt((pdf*res**2).sum(-1))
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, sR=sR)
