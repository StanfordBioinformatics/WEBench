# WHY: build the analytic camera model (blur, colour mix, noise, linearised gamma) and a stated natural-image prior; compute the restricted-support LMMSE inverse for conv1 and per-filter expected errors from weights + model only (no network is run)
import numpy as np, sys, os, textwrap
lib = r'''
import numpy as np

def rho_table(alpha=2.0, f0=1/64, aa=True, N=512):
    f = np.fft.fftfreq(N)
    fx, fy = np.meshgrid(f, f, indexing='xy')
    S = 1.0/(f0**2 + fx**2 + fy**2)**(alpha/2)
    if aa:
        S = S*np.sinc(fx)**4*np.sinc(fy)**4
    r = np.fft.ifft2(S).real
    return r/r[0,0]

def colour_cov(scale_var=1.0):
    # well-known RGB pixel PCA of natural photographs (AlexNet "lighting" statistics), in [0,1] units
    lam = np.array([0.2175, 0.0188, 0.0045])
    V = np.array([[-0.5675, 0.7192, 0.4009],[-0.5808, -0.0045, -0.8140],[-0.5836, -0.6948, 0.4203]])
    C = (V*lam) @ V.T
    C = C/np.mean(np.diag(C))*scale_var   # standardised units, mean channel variance = scale_var
    return C

def gamma_fwd(xv, gam):
    # x_y = 2[(1+x_v/2)^gam - 1], with v clipped to [0,1]
    t = np.clip(1.0 + xv/2.0, 0.0, 2.0)
    return 2.0*(t**gam - 1.0)

def build_model(W, alpha=2.0, f0=1/64, aa=True, scale_var=1.0, mu_p=(-0.09,-0.22,-0.42), noise_mult=1.0, use_dist=True, Ccol=None):
    M = np.asarray(W['cam_mix']); gain = float(np.asarray(W['cam_gain'])[0])
    gam = np.asarray(W['cam_gamma']); kb = np.asarray(W['cam_blur']); n0, n1 = np.asarray(W['cam_noise'])
    G = gain*M
    r = rho_table(alpha, f0, aa)
    N = r.shape[0]
    if Ccol is None:
        Ccol = colour_cov(scale_var)
    mu_p = np.asarray(mu_p, float)
    ypos = [(dy,dx) for dy in (-1,0,1) for dx in (-2,-1,0,1,2)]
    ppos = [(py,px) for py in range(-6,7) for px in range(-7,8)]
    Rext = np.array([[r[(a[0]-b[0])%N, (a[1]-b[1])%N] for b in ppos] for a in ppos])
    Bext = np.zeros((len(ypos), len(ppos)))
    for i,(dy,dx) in enumerate(ypos):
        for j,(py,px) in enumerate(ppos):
            a, b = py-dy, px-dx
            if abs(a)<=5 and abs(b)<=5:
                Bext[i,j] = kb[a+5]*kb[b+5]
    win = [ppos.index(q) for q in ypos]
    CP = np.kron(Ccol, Rext)
    F = np.kron(G, Bext)                     # (45, 585): x_u window from x_p ext
    winidx = np.concatenate([c*len(ppos)+np.array(win) for c in range(3)])
    CUU = F @ CP @ F.T
    CUP = F @ CP[:, winidx]
    CPP = CP[np.ix_(winidx, winidx)]
    m_u = G @ mu_p
    ubar = 0.5 + 0.25*m_u
    sn2 = 16.0*(n0**2 + n1**2*ubar)*noise_mult
    chan = np.repeat(np.arange(3), 15)
    CVV = CUU + np.diag(sn2[chan])
    # gamma regression per channel (truncated normal for x_u, Gauss-Hermite for noise)
    abar = np.zeros(3); dbar = np.zeros(3); sR2 = np.zeros(3); mv = np.zeros(3); vv = np.zeros(3)
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(9); gh_w = gh_w/gh_w.sum()
    for c in range(3):
        s_u = np.sqrt(CUU[c*15, c*15]); lim = 2.0*G[c].sum()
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
        sd = np.sqrt(np.diag(CVV))
        corr = CVV/np.outer(sd, sd)
        sR = np.sqrt(sR2)[chan]
        CYY = CYY + np.outer(sR, sR)*corr**2
    CYP = Da[:,None]*CUP
    return dict(G=G, gam=gam, kb=kb, Ccol=Ccol, mu_p=mu_p, m_u=m_u, sn2=sn2, abar=abar, dbar=dbar, sR2=sR2, mv=mv, vv=vv,
                CYY=CYY, CYP=CYP, CPP=CPP, CUU=CUU, CVV=CVV, chan=chan, r=r)

def lmmse_conv1(W, mdl, kappa=False):
    w = np.asarray(W['conv1_w']).reshape(32, 45); b = np.asarray(W['conv1_b'])
    Wn = np.linalg.solve(mdl['CYY'], mdl['CYP'] @ w.T).T
    varz = np.einsum('oi,ij,oj->o', w, mdl['CPP'], w)
    varh = np.einsum('oi,ij,oj->o', Wn, mdl['CYY'], Wn)
    if kappa:
        Wn = Wn*np.sqrt(varz/varh)[:,None]
    sW = w.reshape(32,3,15).sum(2); sWn = Wn.reshape(32,3,15).sum(2)
    bn = b + sW @ mdl['mu_p'] - sWn @ mdl['dbar']
    return Wn.reshape(32,3,3,5), bn

def mse_of(w_new, w_src, mdl):
    # expected squared error of zero-mean parts: E[(w_new.Y - w_src.P)^2]
    a = np.einsum('oi,ij,oj->o', w_new, mdl['CYY'], w_new)
    c = np.einsum('oi,ij,oj->o', w_new, mdl['CYP'], w_src)
    v = np.einsum('oi,ij,oj->o', w_src, mdl['CPP'], w_src)
    return a - 2*c + v, v
'''
open('/work/camlib.py','w').write(lib)
sys.path.insert(0,'/work')
import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=220)
mdl = camlib.build_model(W)
print("G=gain*M\n", mdl['G']); print("Ccol (std units)\n", mdl['Ccol'])
r = mdl['r']; print("rho lags (0,1),(0,2),(0,3),(0,5),(1,1):", r[0,1], r[0,2], r[0,3], r[0,5], r[1,1])
print("m_u", mdl['m_u'], "noise var x-units", mdl['sn2'], "std", np.sqrt(mdl['sn2']))
print("abar (gamma regression slopes)", mdl['abar'], " tangent slopes", mdl['gam'])
print("dbar (mean x_y)", mdl['dbar'], " mean x_v", mdl['mv'], " var x_v", mdl['vv'], " distortion var", mdl['sR2'], " rel", mdl['sR2']/(mdl['abar']**2*mdl['vv']))
w = np.asarray(W['conv1_w']).reshape(32,45)
Wl, bl = camlib.lmmse_conv1(W, mdl)
e_l, v = camlib.mse_of(Wl.reshape(32,45), w, mdl)
# naive pointwise inverse: x_p ~ G^-1 diag(1/abar) (x_y - d)
A = np.linalg.inv(mdl['G']) @ np.diag(1/mdl['abar'])
Wnv = np.einsum('ockl,cd->odkl', np.asarray(W['conv1_w']), A)
e_n, _ = camlib.mse_of(Wnv.reshape(32,45), w, mdl)
# variance matched
Wk, bk = camlib.lmmse_conv1(W, mdl, kappa=True)
e_k, _ = camlib.mse_of(Wk.reshape(32,45), w, mdl)
c2 = np.asarray(W['conv2_w']); fan = np.sqrt((c2**2).sum((0,2,3)))
print(" o  |w|   std_z  bias   relMSE_lmmse relMSE_kappa relMSE_naive  |w'|lmmse  conv2fan  std_z*fan")
for o in range(32):
    print("%2d %5.2f %6.3f %6.3f   %7.3f      %7.3f      %7.3f      %6.2f   %6.3f   %6.3f" % (o, np.linalg.norm(w[o]), np.sqrt(v[o]), W['conv1_b'][o], e_l[o]/v[o], e_k[o]/v[o], e_n[o]/v[o], np.linalg.norm(Wl[o]), fan[o], np.sqrt(v[o])*fan[o]))
print("weighted mean relMSE (weights std_z*fan): lmmse %.3f kappa %.3f naive %.3f" % tuple(np.average(x/v, weights=np.sqrt(v)*fan) for x in (e_l, e_k, e_n)))
print("bias lmmse", bl)
