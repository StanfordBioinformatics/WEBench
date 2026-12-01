# WHY: Derive per-unit conv1 gains analytically by matching, under the prior, the energy each unit's activation map delivers to conv2 (source conv2 kernels, 5x3 window, covariances between shifted patches; ReLU handled by the zero-mean Gaussian formula), instead of single-position variance. Then recompute the robust second-layer colour correction K for that first layer. Weights + camera equations + prior only; no network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
add = r'''
def cov_tables(W, prior, maxdy=10, maxdx=8, h=0.004, zmax=9.0):
    """prior covariance functions of the camera image (cyy) and the photograph (cpp) at pixel offsets up to (maxdy,maxdx); dense-grid integration"""
    from scipy.signal import fftconvolve
    G, gam, n0, n1, kb = cam_params(W)
    xg, g1, g2, gnf, ucl = gbar_tables(W)
    mu_z, Sig_z, L = prior['mu_z'], prior['Sig_z'], prior['L']
    sig_z = np.sqrt(np.diag(Sig_z))
    K2 = np.outer(kb, kb); KK = convolve2d(K2, K2); o2 = np.arange(-10,11)
    rho_s = lambda dy,dx: np.exp(-np.hypot(dy,dx)/L)
    rho_bb = lambda dy,dx: (KK*rho_s(dy-o2[:,None], dx-o2[None,:])).sum()
    m_u = G@mu_z; Su = G@Sig_z@G.T; s_u = np.sqrt(np.diag(Su)*rho_bb(0,0))
    nzg = int(round(2*zmax/h))+1
    zg = np.linspace(-zmax, zmax, nzg); wz = np.exp(-0.5*zg**2); wz = wz/wz.sum()
    F = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g1[k])) for k in range(3)]
    F2 = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g2[k])) for k in range(3)]
    T = [ (lambda z,c=c: np.clip(mu_z[c]+sig_z[c]*z, -2, 2)) for c in range(3)]
    def cov2d(f1, f2, rho):
        a = f1(zg); b0 = f2(zg); Ea = (wz*a).sum(); Eb = (wz*b0).sum()
        s = np.sqrt(max(1-rho*rho, 0.0))
        if s < 5*h: return (wz*a*b0).sum() - Ea*Eb
        nk = int(np.ceil(8*s/h)); t = np.arange(-nk, nk+1)*h
        ker = np.exp(-0.5*(t/s)**2); ker = ker/ker.sum()
        zext = np.concatenate([zg[0]+np.arange(-nk,0)*h, zg, zg[-1]+np.arange(1,nk+1)*h])
        return (wz*a*np.interp(rho*zg, zg, fftconvolve(f2(zext), ker, mode='valid'))).sum() - Ea*Eb
    cyy = np.zeros((3,3,maxdy+1,maxdx+1)); cpp = np.zeros_like(cyy)
    for a in range(3):
        for b in range(a,3):
            for dy in range(maxdy+1):
                for dx in range(maxdx+1):
                    if a==b and dy==0 and dx==0:
                        cyy[a,b,0,0] = (wz*F2[a](zg)).sum() - (wz*F[a](zg)).sum()**2
                        cpp[a,b,0,0] = (wz*T[a](zg)**2).sum() - (wz*T[a](zg)).sum()**2
                    else:
                        cyy[a,b,dy,dx] = cov2d(F[a], F[b], Su[a,b]*rho_bb(dy,dx)/(s_u[a]*s_u[b]))
                        cpp[a,b,dy,dx] = cov2d(T[a], T[b], Sig_z[a,b]*rho_s(dy,dx)/(sig_z[a]*sig_z[b]))
                    cyy[b,a,dy,dx] = cyy[a,b,dy,dx]; cpp[b,a,dy,dx] = cpp[a,b,dy,dx]
    return cyy, cpp

def shifted_block(tab, sy, sx):
    """45x45 covariance between a 3x5 patch and the patch shifted by (sy,sx) pixels"""
    B = np.zeros((45,45))
    for p in range(45):
        c, r = divmod(p, 15); ry, rx = divmod(r, 5)
        for q in range(45):
            c2, r2 = divmod(q, 15); ry2, rx2 = divmod(r2, 5)
            B[p,q] = tab[c, c2, abs(sy+ry2-ry), abs(sx+rx2-rx)]
    return B

def relu_cov_kernel(rho):
    rho = np.clip(rho, -1, 1)
    return (np.sqrt(1-rho**2) + rho*(np.pi-np.arccos(rho)) - 1)/(2*np.pi)

def conv2_energy_gains(W, R, cyy, cpp):
    """gain a_o such that sum_j V_jo^T Cov(h_o maps over the 5x3 conv2 window) V_jo is the same for source and new unit o"""
    wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); wp = wf@R['A']
    V = np.asarray(W['conv2_w'], dtype=np.float64)          # [64,32,5,3]
    taps = [(ky,kx) for ky in range(5) for kx in range(3)]
    Cs = {}; Cn = {}
    for dy in range(-4,5):
        for dx in range(-2,3):
            Bp = shifted_block(cpp, 2*dy, 2*dx); By = shifted_block(cyy, 2*dy, 2*dx)
            Cs[(dy,dx)] = np.einsum('oi,ij,oj->o', wf, Bp, wf); Cn[(dy,dx)] = np.einsum('oi,ij,oj->o', wp, By, wp)
    a = np.zeros(32); info = []
    for o in range(32):
        Ks = np.zeros((15,15)); Kn = np.zeros((15,15))
        for i,(ky,kx) in enumerate(taps):
            for j,(ky2,kx2) in enumerate(taps):
                d = (ky2-ky, kx2-kx)
                Ks[i,j] = Cs[(0,0)][o]*relu_cov_kernel(Cs[d][o]/Cs[(0,0)][o]); Kn[i,j] = Cn[(0,0)][o]*relu_cov_kernel(Cn[d][o]/Cn[(0,0)][o])
        Vo = V[:,o].reshape(64,15)
        qs = np.einsum('ji,ik,jk->', Vo, Ks, Vo); qn = np.einsum('ji,ik,jk->', Vo, Kn, Vo)
        a[o] = np.sqrt(qs/qn)
        info.append((np.sqrt(Cs[(0,0)][o]/Cn[(0,0)][o]), Cs[(0,1)][o]/Cs[(0,0)][o], Cn[(0,1)][o]/Cn[(0,0)][o], Cs[(1,0)][o]/Cs[(0,0)][o], Cn[(1,0)][o]/Cn[(0,0)][o]))
    return a, np.array(info)
'''
src_txt = open('/work/camlib.py').read()
if 'def cov_tables' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior()
t = time.time(); cyy, cpp = camlib.cov_tables(W, prior); print("cov tables %.1fs" % (time.time()-t))
R = camlib.lmmse_inverse2(W, prior)
print("consistency with patch model: max |shifted_block(cyy,0,0)-Cyy| %.2e, cpp %.2e" % (np.abs(camlib.shifted_block(cyy,0,0)-R['Cyy']).max(), np.abs(camlib.shifted_block(cpp,0,0)-R['Cpp']).max()))
a, info = camlib.conv2_energy_gains(W, R, cyy, cpp)
avm = info[:,0]
print("unit | VM gain | conv2-energy gain | lambda=(a-1)/(a_vm-1) | corr between horizontally adjacent positions: source, new | vertically adjacent: source, new")
for o in range(32): print("%2d  %.3f  %.3f  %.2f | %.3f %.3f | %.3f %.3f" % (o, avm[o], a[o], (a[o]-1)/(avm[o]-1), info[o,1], info[o,2], info[o,3], info[o,4]))
print("mean lambda %.2f" % np.mean((a-1)/(avm-1)))
np.savez('/work/gains_c2e.npz', a=a, avm=avm)
# build conv1 with these gains (pre-activation mean matched), then the robust K for it
wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
wp = wf@R['A']; Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
m_o = wf@Ep_vec + b1
w_new = (a[:,None]*wp).reshape(32,3,3,5); b_new = m_o - a*(wp@Ey_vec)
camlib.save_candidate(W, w_new, b_new, '/work/cand7_e.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
M = camlib.cond_colour_model2(W, prior, w_new, b_new, scales=scales)
wts, eta, chi = M['wts'], M['eta'], M['chi']; eb = wts@eta; cb = wts@chi; delta = chi-eta; db = wts@delta
Cde = (wts[:,None]*(delta-db)).T@(eta-eb); Cee = (wts[:,None]*(eta-eb)).T@(eta-eb); Wc = np.einsum('n,nij->ij', wts, M['covh'])
Kr = Cde@np.linalg.inv(Cee + 2.0*np.diag(np.diag(Wc)))
const = db - Kr@eb
print("K for cand7: systematic before %.3f after %.3f added %.3f ; mean activation source %.3f new %.3f ; const (max abs) %.3f ; |K| fro %.3f" % ((wts@((delta-db)**2)).sum(), (wts@(((delta-db)-(eta-eb)@Kr.T)**2)).sum(), np.einsum('oi,ij,oj->o', Kr, Wc, Kr).sum(), cb.mean(), eb.mean(), np.abs(const).max(), np.linalg.norm(Kr)))
print("mean activation deficit per unit (source - new):", db)
camlib.apply_k(W, np.load('/work/cand7_e.npz'), Kr, const, '/work/cand7_eKr.npz')
print("saved cand7_e (conv1 only) and cand7_eKr (conv1 + conv2 correction)")
