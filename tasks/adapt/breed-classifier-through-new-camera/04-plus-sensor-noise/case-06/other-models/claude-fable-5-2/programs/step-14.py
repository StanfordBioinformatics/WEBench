# WHY: build the generalised analytic design (lambda-weighted Wiener inverse in x_v space + optional activity-conditioned gamma linearisation, all from weights/prior/camera equations), print the model trade-off (signal distortion vs noise variance per lambda), and write candidates W10, W01 (unconditional, lambda=0.1/0.01) and A10 (lambda=0.1 + activity-conditioned linearisation)
import numpy as np, sys
sys.path.insert(0,'/work')
lib3 = r'''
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
'''
open('/work/camlib3.py','w').write(lib3)
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W)
w, b, mu_z, sig_z = L.unit_stats(W, mdl)
c2 = np.asarray(W['conv2_w']); fan = np.sqrt((c2**2).sum((0,2,3))); wt = sig_z*fan
print("lambda | weighted rel signal-distortion var | weighted rel noise var | max |W'| | per-filter (dist, noise) for filters 0,1,3,5,25,12,20")
lin_u = L.linearise(W, mdl, cond=False)
for lam in [1.0, 0.3, 0.1, 0.03, 0.01, 0.003]:
    d = L.design(W, mdl, lam=lam, lin=lin_u)
    rd = d['dist']/sig_z**2; rn = d['v_noise']/sig_z**2
    print("%6.3f | %.3f | %.3f | %7.1f | %s" % (lam, np.average(rd, weights=wt), np.average(rn, weights=wt), np.abs(d['w']).max(), " ".join("(%.2f,%.2f)" % (rd[o], rn[o]) for o in (0,1,3,5,25,12,20))))
lin_c = L.linearise(W, mdl, cond=True)
print("unit: tau=-mu_z/sig_z, mean rho per channel (R,G,B taps), cond mean shift of x_v (G taps avg), abar G-taps min/max (uncond abar G = %.3f)" % lin_u['abar'][0,20])
tau = -mu_z/sig_z
for o in range(32):
    rr = lin_c['rho'][o].reshape(3,15)
    print("%2d tau %+.2f rho %+.2f %+.2f %+.2f | G-tap rho min %+.2f max %+.2f | abarG %.3f..%.3f abarR %.3f..%.3f abarB %.3f..%.3f" % (o, tau[o], rr[0].mean(), rr[1].mean(), rr[2].mean(), rr[1].min(), rr[1].max(),
          lin_c['abar'][o,15:30].min(), lin_c['abar'][o,15:30].max(), lin_c['abar'][o,:15].min(), lin_c['abar'][o,:15].max(), lin_c['abar'][o,30:].min(), lin_c['abar'][o,30:].max()))
for nm, lam, lin in [('W10', 0.1, lin_u), ('W01', 0.01, lin_u), ('A10', 0.1, lin_c)]:
    d = L.design(W, mdl, lam=lam, lin=lin)
    L.save_cand(W, '/work/cand_%s.npz' % nm, conv1_w=d['w'], conv1_b=d['b'])
    print(nm, "saved; bias", d['b'][:8], "max|w|", np.abs(d['w']).max())
