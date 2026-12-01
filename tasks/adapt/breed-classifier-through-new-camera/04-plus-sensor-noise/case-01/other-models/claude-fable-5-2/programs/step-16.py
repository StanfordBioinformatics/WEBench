# WHY: build conv1 candidates with (a) v-domain Wiener / variance-matched design and (b) per-unit conditional statistical linearisation of the inverse gamma (quadrature over the Gaussian prior; weights + camera equations only, no network run); also score passes 6-7
import numpy as np, sys
sys.path.insert(0, '/work')
lib3 = r'''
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

def vdesign(Mo, policy='mmse', c=0.0, K=None):
    """v-domain linear filters Kt (32x45) acting on centred x_v, plus threshold shift theta."""
    K = L.SRC['conv1_w'].reshape(32, 45) if K is None else K
    b = L.SRC['conv1_b']
    Rpp, Rpv, Rvv, Dn = Mo['Rpp'], Mo['Rpv'], Mo['Rvv'], Mo['Dn']
    Gm = Rpv @ np.linalg.inv(Rvv + 1e-9*np.eye(45))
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

def linearize(Mo, De, cond=True, nt=121, nh=41, zthr=0.0):
    """statistical linearisation v ~ alpha*y + beta for every (unit, window element), over the Gaussian prior
    (v censored to its feasible range), conditional on the source pre-activation z_k > zthr (cond=True) or unconditional."""
    K = De['K']; Rpp, Rpv, Rvv = Mo['Rpp'], Mo['Rpv'], Mo['Rvv']
    muz = De['muz']; sdz = np.sqrt(De['varz']); mvr = np.repeat(Mo['mv'], 15)
    cz = K @ Rpv                      # Cov(z_k, v_j)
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
'''
open('/work/camlib3.py', 'w').write(lib3)
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=220)
ref = np.load('/work/pass_1.npz')['source__outputs']
def report(name, out, ref=ref):
    agree = (out.argmax(1) == ref.argmax(1))
    rel = np.linalg.norm(out-ref, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    print("%-12s agree %2d/%d  mean rel err %.3f  median %.3f | drift:" % (name, agree.sum(), len(out), rel.mean(), np.median(rel)), (out-ref).mean(0))
report('g2 toneExact', np.load('/work/pass_6.npz')['source__outputs']); report('g3 acExact', np.load('/work/pass_7.npz')['source__outputs'])
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
# gamma-only candidates (diagnostic)
Mg = L3.model(pr, 'gamma_only'); Dg = L3.vdesign(Mg, 'mmse')
print("check gamma-only Kt == K (gM^-1 x I):", np.abs(Dg['Kt'] - Dg['K'] @ np.kron(np.linalg.inv(L3.gM), np.eye(15))).max())
a_g, b_g = L3.linearize(Mg, Dg, cond=False); a_c, b_c = L3.linearize(Mg, Dg, cond=True)
print("global alpha per channel:", a_g[0].reshape(3, 15)[:, 0], "beta:", b_g[0].reshape(3, 15)[:, 0], " (1/gamma:", 1/L.GAM, ")")
print("cond alpha range per channel: R [%.3f,%.3f] G [%.3f,%.3f] B [%.3f,%.3f]" % (a_c[:, :15].min(), a_c[:, :15].max(), a_c[:, 15:30].min(), a_c[:, 15:30].max(), a_c[:, 30:].min(), a_c[:, 30:].max()))
print("cond alpha unit-mean per channel (first 12 units):\n", a_c.reshape(32, 3, 15).mean(2)[:12])
Kp, bp = L3.assemble(Mg, Dg, a_c, b_c); L.save_candidate('/work/g_cond.npz', Kp, bp)
Kp0, bp0 = L3.assemble(Mg, Dg, a_g, b_g); L.save_candidate('/work/g_glob.npz', Kp0, bp0)
print("gamma-only: |Kp_cond - Kp_glob| / |Kp_glob| per unit:", np.linalg.norm(Kp-Kp0, axis=1)/np.linalg.norm(Kp0, axis=1))
print("gamma-only: DC leak (sum of weights per y-channel) cond minus glob, first 8 units:\n", (Kp-Kp0).reshape(32, 3, 15).sum(2)[:8])
print("bias cond:", bp, "\nbias glob:", bp0)
# gamma-only camera images of the first 16 photos
XP = np.load('/work/XP.npy')[:16].astype(np.float64)
XU = np.einsum('cd,ndhw->nchw', L3.gM, XP)
XYg = np.stack([L.psi(XU[:, c], L.GAM[c]) for c in range(3)], 1)
np.save('/work/r1_xyg.npy', XYg.astype(np.float32))
# full-camera candidates
Mf = L3.model(pr, 'full')
for name, pol, cond, c in (('d_vmac_cond', 'vmac', True, 0.0), ('d_vmac_glob', 'vmac', False, 0.0), ('d_mmse_cond', 'mmse', True, 0.0), ('d_vmac_cond_core', 'vmac', True, 0.5)):
    De = L3.vdesign(Mf, pol, c); al, be = L3.linearize(Mf, De, cond=cond); Kp, bp = L3.assemble(Mf, De, al, be)
    L.save_candidate('/work/%s.npz' % name, Kp, bp)
    print(name, " a_ac:", De['a_ac'], "\n   theta:", De['theta'], " f:", De['f'], "\n   bias:", bp, "\n   |Kp|:", np.linalg.norm(Kp, axis=1))
