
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

def vm_weights(W, R, mode='vm'):
    """per-unit variance matching (mode 'vm') or full unit-covariance matching by the Gaussian OT map (mode 'ot')"""
    from scipy.linalg import sqrtm
    A, Cpp, Cyy = R['A'], R['Cpp'], R['Cyy']
    Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
    w1 = np.asarray(W['conv1_w'], dtype=np.float64); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
    wf = w1.reshape(32,-1); wp = wf@A
    Cs = wf@Cpp@wf.T; Ch = wp@Cyy@wp.T
    m_o = wf@Ep_vec + b1
    if mode == 'vm':
        T = np.diag(np.sqrt(np.diag(Cs)/np.diag(Ch)))
    else:
        Chh = np.real(sqrtm(Ch)); Chi = np.linalg.inv(Chh)
        T = Chi@np.real(sqrtm(Chh@Cs@Chh))@Chi
    wn = T@wp
    return wn.reshape(w1.shape), m_o - wn@Ey_vec, dict(T=T, Cs=Cs, Ch=Ch, m_o=m_o)

def lmmse_inverse2(W, prior, kh=3, kw=5, h=0.003, noise_scale=1.0, zmax=9.0):
    """LMMSE inverse of the camera on a kh x kw patch; all Gaussian integrals on dense grids (accurate for kinked integrands)"""
    from scipy.signal import fftconvolve
    G, gam, n0, n1, kb = cam_params(W)
    W2 = dict(W); W2['cam_noise'] = np.asarray(W['cam_noise'], dtype=np.float64)*noise_scale
    xg, g1, g2, gnf, ucl = gbar_tables(W2)
    mu_z, Sig_z, L = prior['mu_z'], prior['Sig_z'], prior['L']
    sig_z = np.sqrt(np.diag(Sig_z))
    K2 = np.outer(kb, kb); KK = convolve2d(K2, K2)
    o1 = np.arange(-5,6); o2 = np.arange(-10,11)
    rho_s = lambda dy,dx: np.exp(-np.hypot(dy,dx)/L)
    rho_pb = lambda dy,dx: (K2*rho_s(dy-o1[:,None], dx-o1[None,:])).sum()
    rho_bb = lambda dy,dx: (KK*rho_s(dy-o2[:,None], dx-o2[None,:])).sum()
    m_u = G@mu_z; Su = G@Sig_z@G.T; s_u = np.sqrt(np.diag(Su)*rho_bb(0,0)); SzG = Sig_z@G.T
    nzg = int(round(2*zmax/h))+1
    zg = np.linspace(-zmax, zmax, nzg); wz = np.exp(-0.5*zg**2)/np.sqrt(2*np.pi)*h
    wz = wz/wz.sum()
    F = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g1[k])) for k in range(3)]
    F2 = [ (lambda z,k=k: np.interp(m_u[k]+s_u[k]*z, xg, g2[k])) for k in range(3)]
    T = [ (lambda z,c=c: np.clip(mu_z[c]+sig_z[c]*z, -2, 2)) for c in range(3)]
    def mean1(f): return (wz*f(zg)).sum()
    def cov2d(f1, f2, rho):
        a = f1(zg); b0 = f2(zg)
        Ea = (wz*a).sum(); Eb = (wz*b0).sum()
        s = np.sqrt(max(1-rho*rho, 0.0))
        if s < 5*h:
            return (wz*a*b0).sum() - Ea*Eb
        nk = int(np.ceil(8*s/h)); t = np.arange(-nk, nk+1)*h
        ker = np.exp(-0.5*(t/s)**2); ker = ker/ker.sum()
        zext = np.concatenate([zg[0]+np.arange(-nk,0)*h, zg, zg[-1]+np.arange(1,nk+1)*h])
        S = fftconvolve(f2(zext), ker, mode='valid')
        return (wz*a*np.interp(rho*zg, zg, S)).sum() - Ea*Eb
    Ey = np.array([mean1(F[k]) for k in range(3)])
    Vy = np.array([mean1(F2[k]) for k in range(3)]) - Ey**2
    Vsig = np.array([mean1(lambda z,k=k: F[k](z)**2) for k in range(3)]) - Ey**2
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
    return dict(A=A, Ep=Ep, Ey=Ey, Cyy=Cyy, Cpy=Cpy, Cpp=Cpp, m_u=m_u, s_u=s_u, Vy=Vy, Vp=Vp, Vsig=Vsig, xg=xg, g1=g1, gnf=gnf, ucl=ucl)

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

def conv2_preact_variance(W, cyy, cpp, w_new, Mix=None):
    """Var of conv2 pre-activations under the prior: source (wf on photo patches) and new (w_new on camera patches, activations mixed by Mix)"""
    wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); wn = np.asarray(w_new, dtype=np.float64).reshape(32,-1)
    V = np.asarray(W['conv2_w'], dtype=np.float64)
    Vn = V if Mix is None else np.einsum('johw,op->jphw', V, Mix)
    Ss = {}; Sn = {}
    for dy in range(-4,5):
        for dx in range(-2,3):
            Ss[(dy,dx)] = wf@shifted_block(cpp, 2*dy, 2*dx)@wf.T; Sn[(dy,dx)] = wn@shifted_block(cyy, 2*dy, 2*dx)@wn.T
    ss = np.sqrt(np.diag(Ss[(0,0)])); sn = np.sqrt(np.diag(Sn[(0,0)]))
    taps = [(ky,kx) for ky in range(5) for kx in range(3)]
    Hs = np.zeros((480,480)); Hn = np.zeros((480,480))
    for i,(ky,kx) in enumerate(taps):
        for j,(ky2,kx2) in enumerate(taps):
            d = (ky2-ky, kx2-kx)
            # entry [o at tap i, p at tap j] = Cov(h_o(r_i), h_p(r_j)); shifted_block(.,sy,sx)[p,q] pairs patch 1 entry p with patch 2 entry q
            Hs[i*32:(i+1)*32, j*32:(j+1)*32] = np.outer(ss,ss)*relu_cov_kernel(Ss[d]/np.outer(ss,ss))
            Hn[i*32:(i+1)*32, j*32:(j+1)*32] = np.outer(sn,sn)*relu_cov_kernel(Sn[d]/np.outer(sn,sn))
    vs = V.transpose(0,2,3,1).reshape(64,480); vn = Vn.transpose(0,2,3,1).reshape(64,480)
    return np.einsum('ji,ik,jk->j', vs, Hs, vs), np.einsum('ji,ik,jk->j', vn, Hn, vn), ss, sn
