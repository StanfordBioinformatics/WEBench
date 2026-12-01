# WHY: Recompute the analytic second-layer correction under a Gaussian-scale-mixture patch prior (texture amplitude varies between flat and busy regions; log-normal scale, kurtosis ~9), so that texture-driven units are not trusted as colour predictors. Weights + camera equations + prior only; no network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
add = r'''
def cond_colour_model2(W, prior, w_new, b_new, nn=(11,7,5), nq=32, zpts=121, scales=((1.0,1.0),)):
    """as cond_colour_model, but the within-patch (AC) covariance is multiplied by t2 for each (t2, weight) in scales (Gaussian scale mixture)"""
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
    rb = Ps.mean(); a = Ps.mean(1); b = Ppb.mean(0)
    m_u = G@mu_z; Su = G@Sig_z@G.T; SzG = Sig_z@G.T
    Cz0 = np.kron(Sig_z, Ps - np.outer(a,a)/rb); Cu0 = np.kron(Su, Pbb - np.outer(b,b)/rb); Czu0 = np.kron(SzG, Ppb - np.outer(a,b)/rb)
    wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); bs = np.asarray(W['conv1_b'], dtype=np.float64)
    wn = np.asarray(w_new, dtype=np.float64).reshape(32,-1); bn = np.asarray(b_new, dtype=np.float64)
    lam, U = np.linalg.eigh(Sig_z); order = np.argsort(lam)[::-1]; lam = lam[order]; U = U[:,order]
    nodes = [hermegauss(n) for n in nn]
    zq, wq = hermegauss(nq); wq = wq/wq.sum()
    zz = np.linspace(-8, 8, zpts); wz = _phi(zz); wz = wz/wz.sum()
    chan = np.repeat(np.arange(3), 15)
    keys = ['eta','chi','wts','covh','cbar','t2','ms','msn','vs','vsn']
    out = {k: [] for k in keys}
    for (x1,w1) in zip(*nodes[0]):
        for (x2,w2) in zip(*nodes[1]):
            for (x3,w3) in zip(*nodes[2]):
                dc = np.sqrt(rb)*U@(np.sqrt(lam)*np.array([x1,x2,x3]))
                mz = np.repeat(mu_z,15) + np.kron(dc, a/rb)
                mu = np.repeat(m_u,15) + np.kron(G@dc, b/rb)
                for (t2, wsc) in scales:
                    Cz = Cz0*t2; Cu = Cu0*t2; Czu = Czu0*t2
                    vz = np.diag(Cz); vu = np.diag(Cu)
                    sz = np.sqrt(vz); al = (-2-mz)/sz; be = (2-mz)/sz
                    mp = -2*ndtr(al) + 2*(1-ndtr(be)) + mz*(ndtr(be)-ndtr(al)) - sz*(_phi(be)-_phi(al))
                    dp = ndtr(be)-ndtr(al)
                    su = np.sqrt(vu); X = mu[:,None] + su[:,None]*zq[None,:]
                    gb = np.zeros_like(X); qq = np.zeros_like(X)
                    for k in range(3):
                        sel = chan==k
                        gb[sel] = np.interp(X[sel], xg, g1[k]); qq[sel] = np.interp(X[sel], xg, g2[k])
                    my = gb@wq; dg = (gb*zq[None,:])@wq/su; nv = (qq-gb**2)@wq
                    tv = np.maximum((gb**2)@wq - my**2 - dg**2*vu, 0.0)
                    Cyy = (dg[:,None]*Cu*dg[None,:]) + np.diag(nv+tv)
                    ms = wf@mp + bs; msn = wn@my + bn
                    Css = wf@(dp[:,None]*Cz*dp[None,:])@wf.T; Cnn = wn@Cyy@wn.T
                    ss = np.sqrt(np.maximum(np.diag(Css),1e-12)); sn = np.sqrt(np.maximum(np.diag(Cnn),1e-12))
                    chi = relu_mean(ms, ss); eta = relu_mean(msn, sn)
                    rho = np.clip(Cnn/np.outer(sn,sn), -1, 1)
                    r1 = np.maximum(msn[:,None] + sn[:,None]*zz[None,:], 0)
                    m2 = msn[None,:,None] + rho[:,:,None]*sn[None,:,None]*zz[None,None,:]
                    s2 = (sn[None,:]*np.sqrt(np.maximum(1-rho**2, 1e-12)))[:,:,None]
                    Ehh = (r1[:,None,:]*relu_mean(m2, s2)*wz[None,None,:]).sum(-1); Ehh = 0.5*(Ehh+Ehh.T)
                    Ehh[np.arange(32),np.arange(32)] = (msn**2+sn**2)*ndtr(msn/sn) + msn*sn*_phi(msn/sn)
                    for k_,v_ in zip(keys, [eta,chi,w1*w2*w3*wsc,Ehh-np.outer(eta,eta),mu_z+dc,t2,ms,msn,np.diag(Css),np.diag(Cnn)]):
                        out[k_].append(v_)
    for k_ in out: out[k_] = np.array(out[k_])
    out['wts'] = out['wts']/out['wts'].sum()
    return out

def k_correction(M, ridge_rel=1e-4):
    wts = M['wts']; eta, chi = M['eta'], M['chi']
    eb = wts@eta; cb = wts@chi; delta = chi-eta; db = wts@delta
    Cde = (wts[:,None]*(delta-db)).T@(eta-eb); Cee = (wts[:,None]*(eta-eb)).T@(eta-eb)
    Wc = np.einsum('n,nij->ij', wts, M['covh']); Ch = Cee + Wc
    K = Cde@np.linalg.inv(Ch + ridge_rel*np.trace(Ch)/32*np.eye(32))
    before = wts@((delta-db)**2); after = wts@(((delta-db)-(eta-eb)@K.T)**2); added = np.einsum('oi,ij,oj->o', K, Wc, K)
    return K, db-K@eb, dict(before=before, after=after, added=added, eb=eb, cb=cb, Ch=Ch, Wc=Wc, Cee=Cee)

def apply_k(W, cand, K, const, path):
    w2 = np.asarray(W['conv2_w'], dtype=np.float64); b2 = np.asarray(W['conv2_b'], dtype=np.float64)
    outd = {k: np.asarray(cand[k], dtype=np.float64) for k in NAMES}
    outd['conv2_w'] = np.einsum('johw,op->jphw', w2, np.eye(32)+K)
    outd['conv2_b'] = b2 + np.einsum('johw,o->j', w2, const)
    np.savez(path, **outd)
'''
src_txt = open('/work/camlib.py').read()
if 'def cond_colour_model2' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior(); cand = np.load('/work/cand2_vm.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
print("scale mixture (t2, weight):", [(round(a,3), round(b,4)) for a,b in scales], " E[t2]=%.3f kurtosis=%.2f" % (sum(a*b for a,b in scales), 3*sum(a*a*b for a,b in scales)))
t = time.time(); Mg = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b'], scales=scales); print("components %d, %.1fs" % (len(Mg['wts']), time.time()-t))
Kg, cg, ig = camlib.k_correction(Mg)
t = time.time(); M1 = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b']); K1, c1, i1 = camlib.k_correction(M1)
Kold = np.load('/work/K_main.npz')['K']
print("Gaussian-model K reproduced: max |K1-Kold| %.3f (different node counts)" % np.abs(K1-Kold).max())
for nm,(K,c,i) in {'gaussian':(K1,c1,i1), 'scale-mixture':(Kg,cg,ig)}.items():
    print("%-13s systematic err before %.3f after %.3f added fluct %.3f ; |K| fro %.3f max %.3f ; const max %.3f ; mean act source %.3f new %.3f" % (nm, i['before'].sum(), i['after'].sum(), i['added'].sum(), np.linalg.norm(K), np.abs(K).max(), np.abs(c).max(), i['cb'].mean(), i['eb'].mean()))
print("mean activation source vs new (scale mixture), per unit:\n", ig['cb'], "\n", ig['eb'])
print("K column norms (which units are used as predictors): gaussian\n", np.linalg.norm(K1,axis=0), "\nscale-mixture\n", np.linalg.norm(Kg,axis=0))
print("per-unit systematic error before (scale mixture):", ig['before'], "\nafter:", ig['after']+ig['added'])
camlib.apply_k(W, cand, Kg, cg, '/work/cand4_vmKg.npz')
np.savez('/work/K_gsm.npz', K=Kg, const=cg)
d = np.load('/work/cand4_vmKg.npz'); print("saved cand4_vmKg; conv2 rel change %.3f" % (np.linalg.norm(d['conv2_w']-np.asarray(W['conv2_w']))/np.linalg.norm(np.asarray(W['conv2_w']))))
