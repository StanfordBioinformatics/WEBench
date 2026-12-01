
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
