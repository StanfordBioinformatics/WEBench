# WHY: Write a reusable library (camera simulator + analytic LMMSE camera inverse via Gauss-Hermite quadrature; no network involved), build two candidate networks by composing conv1 with the linear camera inverse, and print camera-only diagnostics (neutral-axis reconstruction error, predicted MSE).
import numpy as np, sys, textwrap, os
lib = r'''
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.signal import convolve2d

NAMES = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']

def cam_params(W):
    G = float(np.asarray(W['cam_gain'])[0])*np.asarray(W['cam_mix'], dtype=np.float64)
    gam = np.asarray(W['cam_gamma'], dtype=np.float64)
    n0, n1 = [float(t) for t in np.asarray(W['cam_noise'])]
    kb = np.asarray(W['cam_blur'], dtype=np.float64)
    return G, gam, n0, n1, kb

def camera(W, p, rng=None, noise=True):
    """exact camera of the task on photographs p [n,3,64,64] in [0,1]; returns y in [0,1]"""
    G, gam, n0, n1, kb = cam_params(W)
    p = np.asarray(p, dtype=np.float64)
    q = np.pad(p, ((0,0),(0,0),(5,5),(0,0)), mode='reflect')
    b = sum(kb[i]*q[:,:,i:i+p.shape[2],:] for i in range(11))
    q = np.pad(b, ((0,0),(0,0),(0,0),(5,5)), mode='reflect')
    b = sum(kb[i]*q[:,:,:,i:i+p.shape[3]] for i in range(11))
    u = 0.5 + np.einsum('kc,nchw->nkhw', G, b-0.5)
    if noise:
        e = rng.standard_normal(u.shape)
        v = np.clip(u + e*np.sqrt(n0**2 + n1**2*u), 0, 1)
    else:
        v = np.clip(u, 0, 1)
    y = 0.5*(2*v)**gam[None,:,None,None]
    return y

def default_prior():
    mu_z = (np.array([0.485,0.456,0.406])-0.5)/0.25
    ev = np.array([0.2175,0.0188,0.0045])
    V = np.array([[-0.5675,0.7192,0.4009],[-0.5808,-0.0045,-0.8140],[-0.5836,-0.6948,0.4203]])
    Sig_z = 16*V@np.diag(ev)@V.T
    return dict(mu_z=mu_z, Sig_z=Sig_z, L=16.0)

def gbar_tables(W, nq=80):
    """noise-averaged camera response per channel as function of standardized u (clipped to attainable range)"""
    G, gam, n0, n1, kb = cam_params(W)
    rs = G.sum(1)
    en, ew = hermegauss(nq); ew = ew/ew.sum()
    xg = np.linspace(-6, 6, 12001)
    g1 = np.zeros((3, xg.size)); g2 = np.zeros((3, xg.size)); gnf = np.zeros((3, xg.size)); ucl = np.zeros((3, xg.size))
    for k in range(3):
        u = np.clip(0.5+0.25*xg, 0.5-0.5*rs[k], 0.5+0.5*rs[k])
        sd = np.sqrt(n0**2+n1**2*u)
        v = np.clip(u[:,None]+en[None,:]*sd[:,None], 0, 1)
        xy = (0.5*(2*v)**gam[k]-0.5)/0.25
        g1[k] = (xy*ew).sum(1); g2[k] = (xy**2*ew).sum(1)
        gnf[k] = (0.5*(2*u)**gam[k]-0.5)/0.25
        ucl[k] = (u-0.5)/0.25
    return xg, g1, g2, gnf, ucl

def lmmse_inverse(W, prior, kh=3, kw=5, nz=96, noise_scale=1.0):
    G, gam, n0, n1, kb = cam_params(W)
    if noise_scale != 1.0:
        W2 = dict(W); W2['cam_noise'] = np.asarray(W['cam_noise'])*noise_scale
        xg, g1, g2, gnf, ucl = gbar_tables(W2)
    else:
        xg, g1, g2, gnf, ucl = gbar_tables(W)
    mu_z, Sig_z, L = prior['mu_z'], prior['Sig_z'], prior['L']
    sig_z = np.sqrt(np.diag(Sig_z))
    K2 = np.outer(kb, kb); KK = convolve2d(K2, K2)
    o1 = np.arange(-5,6); o2 = np.arange(-10,11)
    rho_s = lambda dy,dx: np.exp(-np.hypot(dy,dx)/L)
    rho_pb = lambda dy,dx: (K2*rho_s(dy-o1[:,None], dx-o1[None,:])).sum()
    rho_bb = lambda dy,dx: (KK*rho_s(dy-o2[:,None], dx-o2[None,:])).sum()
    m_u = G@mu_z
    Su = G@Sig_z@G.T
    s_u = np.sqrt(np.diag(Su)*rho_bb(0,0))
    SzG = Sig_z@G.T
    zn, zw = hermegauss(nz); zw = zw/zw.sum()
    F = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g1[k])) for k in range(3)]
    F2 = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g2[k])) for k in range(3)]
    T = [ (lambda z,c=c: np.clip(mu_z[c]+sig_z[c]*z, -2, 2)) for c in range(3)]
    def mean1(f): return (zw*f(zn)).sum()
    def cov2d(f1, f2, rho):
        rho = float(np.clip(rho, -1, 1))
        a = f1(zn)
        zz = rho*zn[:,None] + np.sqrt(max(1-rho*rho,0.0))*zn[None,:]
        b = f2(zz)
        return (zw[:,None]*zw[None,:]*a[:,None]*b).sum() - (zw*a).sum()*(zw*f2(zn)).sum()
    Ey = np.array([mean1(F[k]) for k in range(3)])
    Vy = np.array([mean1(F2[k]) for k in range(3)]) - Ey**2
    Ep = np.array([mean1(T[c]) for c in range(3)])
    Vp = np.array([mean1(lambda z,c=c: T[c](z)**2) for c in range(3)]) - Ep**2
    n = kh*kw
    cyy = {}; cpy = {}; cpp = {}
    Cyy = np.zeros((3*n,3*n)); Cpy = np.zeros((3*n,3*n)); Cpp = np.zeros((3*n,3*n))
    for a in range(3):
        for b in range(3):
            for i in range(n):
                for j in range(n):
                    dy = abs(i//kw - j//kw); dx = abs(i%kw - j%kw)
                    key = (a,b,dy,dx)
                    if key not in cyy:
                        if a==b and dy==0 and dx==0:
                            cyy[key] = Vy[a]; cpp[key] = Vp[a]
                        else:
                            cyy[key] = cov2d(F[a], F[b], Su[a,b]*rho_bb(dy,dx)/(s_u[a]*s_u[b]))
                            cpp[key] = cov2d(T[a], T[b], Sig_z[a,b]*rho_s(dy,dx)/(sig_z[a]*sig_z[b]))
                        cpy[key] = cov2d(T[a], F[b], SzG[a,b]*rho_pb(dy,dx)/(sig_z[a]*s_u[b]))
                    Cyy[a*n+i, b*n+j] = cyy[key]; Cpy[a*n+i, b*n+j] = cpy[key]; Cpp[a*n+i, b*n+j] = cpp[key]
    A = Cpy@np.linalg.inv(Cyy)
    return dict(A=A, Ep=Ep, Ey=Ey, Cyy=Cyy, Cpy=Cpy, Cpp=Cpp, m_u=m_u, s_u=s_u, Vy=Vy, Vp=Vp, xg=xg, g1=g1, gnf=gnf, ucl=ucl)

def compose_conv1(W, A, Ep_vec, Ey_vec):
    """conv1' = conv1 o (p_hat = Ep + A (y - Ey)); A [45,45] maps camera patch -> photo patch, ordering (c,dy,dx)"""
    w1 = np.asarray(W['conv1_w'], dtype=np.float64); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
    wf = w1.reshape(32, -1)
    w_new = (wf@A).reshape(w1.shape)
    b_new = b1 + wf@(Ep_vec - A@Ey_vec)
    return w_new, b_new

def save_candidate(W, w_new, b_new, path):
    out = {k: np.asarray(W[k], dtype=np.float64).copy() for k in NAMES}
    out['conv1_w'] = np.asarray(w_new, dtype=np.float64); out['conv1_b'] = np.asarray(b_new, dtype=np.float64)
    np.savez(path, **out)
'''
open('/work/camlib.py','w').write(lib)
sys.path.insert(0,'/work')
import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=170)
G, gam, n0, n1, kb = camlib.cam_params(W)
prior = camlib.default_prior()
print("prior mean (std units):", prior['mu_z']); print("prior cov:\n", prior['Sig_z'])
R = camlib.lmmse_inverse(W, prior)
A = R['A']
print("E[p] clipped:", R['Ep'], "Var p:", R['Vp'], " E[y]:", R['Ey'], "Var y:", R['Vy'], " m_u:", R['m_u'], "s_u:", R['s_u'])
print("cond(Cyy): %.1f" % np.linalg.cond(R['Cyy']))
post = R['Cpp'] - A@R['Cpy'].T
d = np.diag(post).reshape(3,3,5); pv = np.diag(R['Cpp']).reshape(3,3,5)
print("posterior MSE / prior var, per colour (centre pixel):", d[:,1,2]/pv[:,1,2])
print("posterior RMSE (std units) centre:", np.sqrt(d[:,1,2]))
# ---- simple candidate: per-channel LS line of u on noise-free y, exact unmix
zn, zw = np.polynomial.hermite_e.hermegauss(96); zw = zw/zw.sum()
alpha = np.zeros(3); off = np.zeros(3)
for k in range(3):
    x = R['m_u'][k]+R['s_u'][k]*zn
    uu = np.interp(x, R['xg'], R['ucl'][k]); yy = np.interp(x, R['xg'], R['gnf'][k])
    Eu=(zw*uu).sum(); Eyk=(zw*yy).sum()
    alpha[k] = (zw*(uu-Eu)*(yy-Eyk)).sum()/(zw*(yy-Eyk)**2).sum(); off[k] = Eu-alpha[k]*Eyk
print("LS inverse-gamma lines: alpha", alpha, "offset", off, " (tangent slopes 1/gamma:", 1/gam, ")")
Ginv = np.linalg.inv(G)
B_simple = Ginv@np.diag(alpha); o_simple = Ginv@off
A_simple = np.kron(B_simple, np.eye(15))
w_s, b_s = camlib.compose_conv1(W, A_simple, np.repeat(o_simple,15), np.zeros(45))
camlib.save_candidate(W, w_s, b_s, '/work/cand_simple.npz')
w_l, b_l = camlib.compose_conv1(W, A, np.repeat(R['Ep'],15), np.repeat(R['Ey'],15))
camlib.save_candidate(W, w_l, b_l, '/work/cand_lmmse.npz')
np.savez('/work/lmmse_main.npz', A=A, Ep=R['Ep'], Ey=R['Ey'], B_simple=B_simple, o_simple=o_simple)
# ---- camera-only diagnostics: reconstruct uniform colours (noise-free camera of a uniform patch)
def cam_colour(c_std):
    xu = G@np.asarray(c_std); return 2*((1+xu/2)**gam-1)
def est_lmmse(xy):
    ph = np.repeat(R['Ep'],15) + A@(np.repeat(xy,15)-np.repeat(R['Ey'],15)); return ph.reshape(3,3,5)[:,1,2]
print("\nneutral axis: m | simple est - m | lmmse est - m")
for m in [-1.9,-1.6,-1.2,-0.8,-0.4,0,0.4,0.8,1.2,1.6,1.9]:
    xy = cam_colour([m,m,m]); print("%5.2f"%m, B_simple@xy+o_simple-m, est_lmmse(xy)-m)
cols = {'orange fur':(0.65,0.4,0.2),'grass':(0.3,0.45,0.2),'blue-grey':(0.45,0.52,0.62),'cream':(0.85,0.78,0.65),'pink':(0.8,0.62,0.58),'dark brown':(0.3,0.2,0.13),'fawn':(0.75,0.6,0.42),'black':(0.07,0.07,0.07),'white':(0.93,0.93,0.93),'sat red':(0.8,0.15,0.1),'sat blue':(0.1,0.2,0.8)}
print("\ncolour | true std | simple err | lmmse err")
for nm,c in cols.items():
    cs = (np.array(c)-0.5)/0.25; xy = cam_colour(cs); print("%-11s"%nm, cs, B_simple@xy+o_simple-cs, est_lmmse(xy)-cs)
print("\nLMMSE colour DC gain matrix (sum over camera patch of weights for centre photo pixel):\n", A.reshape(3,3,5,3,15)[:,1,2].sum(-1))
print("simple colour matrix:\n", B_simple)
Ac = A.reshape(3,3,5,3,3,5)
print("\nweights for centre G photo pixel from camera G channel (3x5):\n", Ac[1,1,2,1]); print("from camera R:\n", Ac[1,1,2,0]); print("from camera B:\n", Ac[1,1,2,2])
print("weights for centre R photo pixel from camera R channel (3x5):\n", Ac[0,1,2,0])
print("conv1 new weight rms: simple %.3f lmmse %.3f (orig %.3f)" % (np.sqrt((w_s**2).mean()), np.sqrt((w_l**2).mean()), np.sqrt((np.asarray(W['conv1_w'])**2).mean())))
print("bias orig", np.asarray(W['conv1_b'])[:8], "\nsimple", b_s[:8], "\nlmmse", b_l[:8])
