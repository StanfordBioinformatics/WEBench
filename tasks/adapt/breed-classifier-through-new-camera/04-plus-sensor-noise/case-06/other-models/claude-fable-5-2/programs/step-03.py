# WHY: sensitivity analysis from weights + model only: (1) how the LMMSE conv1 design and its expected error depend on the assumed image prior, (2) how much error is due to noise vs blur vs the 3x5 support restriction (large-support bound)
import numpy as np, sys
sys.path.insert(0,'/work')
lib2 = r'''
import numpy as np
from camlib import rho_table, colour_cov, gamma_fwd

def build_model2(W, alpha=2.0, f0=1/64, aa=True, scale_var=1.0, mu_p=(-0.09,-0.22,-0.42), noise_mult=1.0, use_dist=True, hy=1, hx=2, Ccol=None, blur=True):
    """General y-window (2hy+1)x(2hx+1); the target photo window is always the central 3x5."""
    M = np.asarray(W['cam_mix']); gain = float(np.asarray(W['cam_gain'])[0])
    gam = np.asarray(W['cam_gamma']); kb = np.asarray(W['cam_blur']) if blur else np.eye(11)[5]; n0, n1 = np.asarray(W['cam_noise'])
    G = gain*M
    r = rho_table(alpha, f0, aa); N = r.shape[0]
    if Ccol is None: Ccol = colour_cov(scale_var)
    mu_p = np.asarray(mu_p, float)
    ypos = [(dy,dx) for dy in range(-hy,hy+1) for dx in range(-hx,hx+1)]
    tpos = [(dy,dx) for dy in (-1,0,1) for dx in (-2,-1,0,1,2)]
    ppos = [(py,px) for py in range(-hy-5,hy+6) for px in range(-hx-5,hx+6)]
    ny, npp = len(ypos), len(ppos)
    pa = np.array(ppos)
    dyy = (pa[:,None,0]-pa[None,:,0]) % N; dxx = (pa[:,None,1]-pa[None,:,1]) % N
    Rext = r[dyy, dxx]
    Bext = np.zeros((ny, npp))
    for i,(dy,dx) in enumerate(ypos):
        for j,(py,px) in enumerate(ppos):
            a, b = py-dy, px-dx
            if abs(a)<=5 and abs(b)<=5: Bext[i,j] = kb[a+5]*kb[b+5]
    win = [ppos.index(q) for q in tpos]
    winidx = np.concatenate([c*npp+np.array(win) for c in range(3)])
    # avoid the huge kron: use structure  C_P = Ccol (x) Rext ;  F = G (x) Bext
    BR = Bext @ Rext                     # (ny, npp)
    BRB = BR @ Bext.T                    # (ny, ny)
    GC = G @ Ccol                        # (3,3)
    CUU = np.kron(GC @ G.T, BRB)
    CUP = np.kron(GC, BR[:, win])        # (3ny, 45)
    CPP = np.kron(Ccol, Rext[np.ix_(win, win)])
    m_u = G @ mu_p; ubar = 0.5 + 0.25*m_u
    sn2 = 16.0*(n0**2 + n1**2*ubar)*noise_mult
    chan = np.repeat(np.arange(3), ny)
    CVV = CUU + np.diag(sn2[chan])
    abar = np.zeros(3); dbar = np.zeros(3); sR2 = np.zeros(3); mv = np.zeros(3); vv = np.zeros(3)
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(9); gh_w = gh_w/gh_w.sum()
    for c in range(3):
        s_u = np.sqrt(CUU[c*ny, c*ny]); lim = 2.0*G[c].sum()
        xs = np.linspace(-lim, lim, 4001)
        w = np.exp(-0.5*((xs-m_u[c])/s_u)**2); w /= w.sum()
        sn = 4.0*np.sqrt((n0**2 + n1**2*(0.5+0.25*xs))*noise_mult)
        XV = xs[:,None] + sn[:,None]*gh_x[None,:]
        WW = w[:,None]*gh_w[None,:]
        Yv = gamma_fwd(XV, gam[c])
        EX = (WW*XV).sum(); EY = (WW*Yv).sum()
        VX = (WW*(XV-EX)**2).sum(); VY = (WW*(Yv-EY)**2).sum(); CXY = (WW*(XV-EX)*(Yv-EY)).sum()
        abar[c] = CXY/VX; dbar[c] = EY; sR2[c] = max(VY - CXY**2/VX, 0.0); mv[c] = EX; vv[c] = VX
    Da = abar[chan]
    CYY = (Da[:,None]*CVV)*Da[None,:]
    if use_dist:
        sd = np.sqrt(np.diag(CVV)); corr = CVV/np.outer(sd, sd)
        sR = np.sqrt(sR2)[chan]
        CYY = CYY + np.outer(sR, sR)*corr**2
    CYP = Da[:,None]*CUP
    return dict(G=G, gam=gam, kb=kb, Ccol=Ccol, mu_p=mu_p, m_u=m_u, sn2=sn2, abar=abar, dbar=dbar, sR2=sR2, mv=mv, vv=vv,
                CYY=CYY, CYP=CYP, CPP=CPP, CUU=CUU, CVV=CVV, chan=chan, r=r, ny=ny)

def lmmse_w(W, mdl):
    w = np.asarray(W['conv1_w']).reshape(32, 45)
    return np.linalg.solve(mdl['CYY'], mdl['CYP'] @ w.T).T
'''
open('/work/camlib2.py','w').write(lib2)
import camlib, camlib2
np.set_printoptions(precision=4, suppress=True, linewidth=220)
w = np.asarray(W['conv1_w']).reshape(32,45)
c2 = np.asarray(W['conv2_w']); fan = np.sqrt((c2**2).sum((0,2,3)))
priors = {'a2_aa_f64': dict(alpha=2.0, f0=1/64, aa=True), 'a2_noaa': dict(alpha=2.0, f0=1/64, aa=False), 'a2.5_aa': dict(alpha=2.5, f0=1/64, aa=True),
          'a3_aa': dict(alpha=3.0, f0=1/64, aa=True), 'a2_aa_f256': dict(alpha=2.0, f0=1/256, aa=True), 'a2.5_aa_f32': dict(alpha=2.5, f0=1/32, aa=True)}
mods = {k: camlib2.build_model2(W, **v) for k,v in priors.items()}
des = {k: camlib2.lmmse_w(W, m) for k,m in mods.items()}
print("prior: rho(0,1) rho(0,2) rho(1,1) rho(0,4)")
for k,m in mods.items():
    r = m['r']; print("  %-12s %.3f %.3f %.3f %.3f  abar %s dbar %s" % (k, r[0,1], r[0,2], r[1,1], r[0,4], m['abar'], m['dbar']))
print("\ncross-evaluated weighted-mean relative MSE (rows: design prior, cols: evaluation prior); last row = naive pointwise inverse; weights = std_z*fan under eval prior")
names = list(mods)
print(" "*14 + " ".join("%-11s" % n for n in names))
for kd in names + ['naive']:
    row = []
    for ke in names:
        me = mods[ke]
        if kd == 'naive':
            A = np.linalg.inv(me['G']) @ np.diag(1/me['abar'])
            wd = np.einsum('ockl,cd->odkl', np.asarray(W['conv1_w']), A).reshape(32,45)
        else:
            wd = des[kd]
        e, v = camlib.mse_of(wd, w, me)
        row.append(np.average(e/v, weights=np.sqrt(v)*fan))
    print("%-13s " % kd + " ".join("%-11.3f" % x for x in row))
print("\nper-filter std_z under each prior:")
for ke in names:
    e, v = camlib.mse_of(des[ke], w, mods[ke]); print("  %-12s" % ke, np.sqrt(v))
print("\nper-filter relMSE (own-prior LMMSE):")
for ke in names:
    e, v = camlib.mse_of(des[ke], w, mods[ke]); print("  %-12s" % ke, e/v)
# cause decomposition under two priors
for ke in ['a2_aa_f64', 'a2.5_aa']:
    kw = priors[ke]
    base = mods[ke]; e0, v0 = camlib.mse_of(des[ke], w, base)
    out = {}
    for tag, extra in [('no noise 3x5', dict(noise_mult=1e-6, use_dist=False)), ('no blur 3x5', dict(blur=False)), ('noise 7x9 window', dict(hy=3, hx=4)), ('noise 11x13 window', dict(hy=5, hx=6))]:
        m = camlib2.build_model2(W, **kw, **extra)
        wd = np.linalg.solve(m['CYY'], m['CYP'] @ w.T).T
        e = np.einsum('oi,ij,oj->o', wd, m['CYY'], wd) - 2*np.einsum('oi,ij,oj->o', wd, m['CYP'], w) + v0
        out[tag] = e/v0
    print("\nprior", ke, ": weighted relMSE  3x5 full model %.3f" % np.average(e0/v0, weights=np.sqrt(v0)*fan), " | " + " | ".join("%s %.3f" % (t, np.average(x, weights=np.sqrt(v0)*fan)) for t,x in out.items()))
    for t,x in out.items(): print("   %-20s" % t, x)
