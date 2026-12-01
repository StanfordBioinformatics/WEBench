# WHY: Analytic second-layer compensation of the systematic (local-colour-dependent) first-layer error left by the camera gamma. Moment calculation under the stated Gaussian prior, conditional on the local mean colour (Gauss-Hermite nodes): expected source activations chi(c), expected new activations eta(c), within-node covariance of new activations; K = Cov(chi-eta, eta) Cov(h')^-1 is folded into conv2 as (I+K). Uses weights, camera equations and the prior only; no network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr
from scipy.signal import convolve2d
np.set_printoptions(precision=3, suppress=True, linewidth=200)
add = r'''
def _phi(x): return np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

def relu_mean(m, s):
    from scipy.special import ndtr
    s = np.maximum(s, 1e-9); a = m/s
    return m*ndtr(a) + s*_phi(a)

def cond_colour_model(W, prior, w_new, b_new, nn=(15,9,7), nq=32, zpts=161, src_w=None, src_b=None):
    """moments of source conv1 activations h (on the photo patch) and new conv1 activations h' (on the camera patch),
       conditional on the patch-mean colour; Gaussian prior, camera linearised (Bussgang) within each node"""
    from scipy.special import ndtr
    G, gam, n0, n1, kb = cam_params(W)
    xg, g1, g2, gnf, ucl = gbar_tables(W)
    mu_z, Sig_z, L = prior['mu_z'], prior['Sig_z'], prior['L']
    K2 = np.outer(kb, kb); KK = convolve2d(K2, K2)
    o1 = np.arange(-5,6); o2 = np.arange(-10,11)
    rho_s = lambda dy,dx: np.exp(-np.hypot(dy,dx)/L)
    rho_pb = lambda dy,dx: (K2*rho_s(dy-o1[:,None], dx-o1[None,:])).sum()
    rho_bb = lambda dy,dx: (KK*rho_s(dy-o2[:,None], dx-o2[None,:])).sum()
    pos = [(i//5, i%5) for i in range(15)]
    Ps = np.array([[rho_s(a[0]-b[0], a[1]-b[1]) for b in pos] for a in pos])
    Ppb = np.array([[rho_pb(a[0]-b[0], a[1]-b[1]) for b in pos] for a in pos])
    Pbb = np.array([[rho_bb(a[0]-b[0], a[1]-b[1]) for b in pos] for a in pos])
    rb = Ps.mean(); a = Ps.mean(1); b = Ppb.mean(0)       # b_r = mean over photo positions r' of rho_pb(r - r')
    m_u = G@mu_z; Su = G@Sig_z@G.T; SzG = Sig_z@G.T
    Cz = np.kron(Sig_z, Ps - np.outer(a,a)/rb)
    Cu = np.kron(Su, Pbb - np.outer(b,b)/rb)
    Czu = np.kron(SzG, Ppb - np.outer(a,b)/rb)
    vz = np.diag(Cz).copy(); vu = np.diag(Cu).copy()
    wf = (np.asarray(W['conv1_w'], dtype=np.float64) if src_w is None else src_w).reshape(32,-1)
    bs = np.asarray(W['conv1_b'], dtype=np.float64) if src_b is None else src_b
    wn = np.asarray(w_new, dtype=np.float64).reshape(32,-1); bn = np.asarray(b_new, dtype=np.float64)
    lam, U = np.linalg.eigh(Sig_z); order = np.argsort(lam)[::-1]; lam = lam[order]; U = U[:,order]
    nodes = [hermegauss(n) for n in nn]
    zq, wq = hermegauss(nq); wq = wq/wq.sum()
    zz = np.linspace(-8, 8, zpts); wz = _phi(zz); wz = wz/wz.sum()
    chan = np.repeat(np.arange(3), 15)
    out = dict(eta=[], chi=[], wts=[], covh=[], cbar=[], ms=[], msn=[], vs=[], vsn=[], css=[])
    for i1,(x1,w1) in enumerate(zip(*nodes[0])):
        for i2,(x2,w2) in enumerate(zip(*nodes[1])):
            for i3,(x3,w3) in enumerate(zip(*nodes[2])):
                wt = w1*w2*w3
                dc = np.sqrt(rb)*U@(np.sqrt(lam)*np.array([x1,x2,x3]))          # cbar - mu_z
                mz = np.repeat(mu_z,15) + np.kron(dc, a/rb)
                mu = np.repeat(m_u,15) + np.kron(G@dc, b/rb)
                # photo side: clip(z,-2,2)
                sz = np.sqrt(vz); al = (-2-mz)/sz; be = (2-mz)/sz
                mp = -2*ndtr(al) + 2*(1-ndtr(be)) + mz*(ndtr(be)-ndtr(al)) - sz*(_phi(be)-_phi(al))
                dp = ndtr(be)-ndtr(al)
                # camera side
                su = np.sqrt(vu); X = mu[:,None] + su[:,None]*zq[None,:]
                gb = np.zeros_like(X); qq = np.zeros_like(X)
                for k in range(3):
                    sel = chan==k
                    gb[sel] = np.interp(X[sel], xg, g1[k]); qq[sel] = np.interp(X[sel], xg, g2[k])
                my = gb@wq
                dg = (gb*zq[None,:])@wq/su
                nv = (qq-gb**2)@wq
                tv = np.maximum((gb**2)@wq - my**2 - dg**2*vu, 0.0)
                Cyy = (dg[:,None]*Cu*dg[None,:]) + np.diag(nv+tv)
                Cpp = dp[:,None]*Cz*dp[None,:]
                Cpy = dp[:,None]*Czu*dg[None,:]
                ms = wf@mp + bs; msn = wn@my + bn
                Css = wf@Cpp@wf.T; Cnn = wn@Cyy@wn.T; Csn = wf@Cpy@wn.T
                ss = np.sqrt(np.maximum(np.diag(Css),1e-12)); sn = np.sqrt(np.maximum(np.diag(Cnn),1e-12))
                chi = relu_mean(ms, ss); eta = relu_mean(msn, sn)
                # within-node covariance of h' (new activations): E[relu(X1) relu(X2)] by 1-D integration
                rho = np.clip(Cnn/np.outer(sn,sn), -1, 1)
                x1v = msn[:,None] + sn[:,None]*zz[None,:]                              # [32,Z]
                r1 = np.maximum(x1v, 0)
                m2 = msn[None,:,None] + rho[:,:,None]*sn[None,:,None]*zz[None,None,:]   # [p,q,Z]
                s2 = (sn[None,:]*np.sqrt(np.maximum(1-rho**2, 1e-12)))[:,:,None]
                e2 = relu_mean(m2, s2)
                Ehh = (r1[:,None,:]*e2*wz[None,None,:]).sum(-1)
                Ehh = 0.5*(Ehh+Ehh.T)
                d2 = (msn**2+sn**2)*ndtr(msn/sn) + msn*sn*_phi(msn/sn)
                Ehh[np.arange(32),np.arange(32)] = d2
                covh = Ehh - np.outer(eta, eta)
                for k_,v_ in zip(['eta','chi','wts','covh','cbar','ms','msn','vs','vsn','css'], [eta,chi,wt,covh,mu_z+dc,ms,msn,np.diag(Css),np.diag(Cnn),np.diag(Csn)]):
                    out[k_].append(v_)
    for k_ in out: out[k_] = np.array(out[k_])
    out['wts'] = out['wts']/out['wts'].sum()
    return out
'''
src_txt = open('/work/camlib.py').read()
if 'def cond_colour_model' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior()
cand = np.load('/work/cand2_vm.npz')
t = time.time(); M = camlib.cond_colour_model(W, prior, cand['conv1_w'], cand['conv1_b']); print("nodes %d, time %.1fs" % (len(M['wts']), time.time()-t))
wts = M['wts']; eta, chi = M['eta'], M['chi']
# sanity: total pre-activation variances in the mixture model vs variance-matching targets
ms_bar = wts@M['ms']; msn_bar = wts@M['msn']
vs_tot = wts@M['vs'] + wts@(M['ms']-ms_bar)**2; vsn_tot = wts@M['vsn'] + wts@(M['msn']-msn_bar)**2
R = dict(np.load('/work/R_main.npz')); wf = np.asarray(W['conv1_w']).reshape(32,-1)
tgt = np.einsum('oi,ij,oj->o', wf, R['Cpp'], wf)
print("pre-activation variance: source target (global model)", tgt[:8], "\n mixture-model source", vs_tot[:8], "\n mixture-model new   ", vsn_tot[:8])
print("mean pre-act: source %s new %s" % (ms_bar[:6], msn_bar[:6]))
eb = wts@eta; cb = wts@chi; delta = chi-eta; db = wts@delta
print("mean activation: source", cb[:10], "\n new   ", eb[:10])
Cb_de = (wts[:,None]*(delta-db)).T@(eta-eb)
Cb_ee = (wts[:,None]*(eta-eb)).T@(eta-eb)
Wc = np.einsum('n,nij->ij', wts, M['covh'])
Ch = Cb_ee + Wc
ridge = 1e-4*np.trace(Ch)/32
K = Cb_de@np.linalg.inv(Ch + ridge*np.eye(32))
sys_before = wts@((delta-db)**2)
resid = (delta-db) - (eta-eb)@K.T
sys_after = wts@(resid**2)
noise_added = np.einsum('oi,ij,oj->o', K, Wc, K)
print("systematic colour-dependent error variance per unit (before):", sys_before)
print("after correction (systematic part):", sys_after)
print("fluctuation variance added by correction:", noise_added)
print("TOTAL: before %.4f  after-systematic %.4f  added-noise %.4f  => net %.4f ; activation variance (new) total %.3f" % (sys_before.sum(), sys_after.sum(), noise_added.sum(), sys_after.sum()+noise_added.sum(), np.trace(Ch)))
print("K: max abs %.3f, fro %.3f ; eig(Ch) range %.2e..%.2e ; const shift max abs %.3f" % (np.abs(K).max(), np.linalg.norm(K), np.linalg.eigvalsh(Ch).min(), np.linalg.eigvalsh(Ch).max(), np.abs(db-K@eb).max()))
np.savez('/work/K_main.npz', K=K, const=db-K@eb, eb=eb, cb=cb)
w2 = np.asarray(W['conv2_w'], dtype=np.float64); b2 = np.asarray(W['conv2_b'], dtype=np.float64)
Mx = np.eye(32)+K
w2n = np.einsum('johw,op->jphw', w2, Mx)
b2n = b2 + np.einsum('johw,o->j', w2, db-K@eb)
outd = {k: np.asarray(cand[k], dtype=np.float64) for k in camlib.NAMES}
outd['conv2_w'] = w2n; outd['conv2_b'] = b2n
np.savez('/work/cand3_vmK.npz', **outd)
print("conv2 change: rel fro %.3f ; bias change max %.3f" % (np.linalg.norm(w2n-w2)/np.linalg.norm(w2), np.abs(b2n-b2).max()))
