# WHY: Replace the inaccurate Gauss-Hermite 2-D quadrature in the LMMSE camera inverse by dense-grid integration (inner Gaussian smoothing via convolution), verify convergence under grid refinement, and rebuild the variance-matched candidates. Camera/prior equations and weight composition only; no network is run.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=190)
add = r'''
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
'''
src_txt = open('/work/camlib.py').read()
if 'def lmmse_inverse2' not in src_txt: open('/work/camlib.py','a').write(add)
import importlib; importlib.reload(camlib)
prior = camlib.default_prior()
t=time.time(); Ra = camlib.lmmse_inverse2(W, prior, h=0.003); ta=time.time()-t
t=time.time(); Rb = camlib.lmmse_inverse2(W, prior, h=0.0015); tb=time.time()-t
for k in ['Cyy','Cpy','Cpp','A']:
    print("%s: max abs diff h=0.003 vs 0.0015: %.2e (max abs %.2f)" % (k, np.abs(Ra[k]-Rb[k]).max(), np.abs(Rb[k]).max()))
w1 = np.asarray(W['conv1_w']).reshape(32,-1)
print("conv1' weights rel diff between grids: %.2e ; times %.1fs %.1fs" % (np.linalg.norm(w1@Ra['A']-w1@Rb['A'])/np.linalg.norm(w1@Rb['A']), ta, tb))
Rold = camlib.lmmse_inverse(W, prior)
print("old (GH 96) vs new: rel diff in conv1' weights %.3f ; max abs diff A %.3f" % (np.linalg.norm(w1@Rold['A']-w1@Rb['A'])/np.linalg.norm(w1@Rb['A']), np.abs(Rold['A']-Rb['A']).max()))
J = np.block([[Rb['Cpp'], Rb['Cpy']],[Rb['Cpy'].T, Rb['Cyy']]])
print("min eig joint cov %.3e ; cond(Cyy) %.0f ; min eig Cyy %.2e ; noise var %s" % (np.linalg.eigvalsh(J).min(), np.linalg.cond(Rb['Cyy']), np.linalg.eigvalsh(Rb['Cyy']).min(), Rb['Vy']-Rb['Vsig']))
R = Rb; A = R['A']
post = R['Cpp']-A@R['Cpy'].T
print("posterior RMSE centre pixel:", np.sqrt(np.diag(post).reshape(3,3,5)[:,1,2]))
print("DC colour gain:\n", A.reshape(3,3,5,3,15)[:,1,2].sum(-1))
Ac = A.reshape(3,3,5,3,3,5)
print("centre G photo pixel from camera G:\n", Ac[1,1,2,1], "\nfrom camera R:\n", Ac[1,1,2,0])
np.savez('/work/R_main.npz', **{k: R[k] for k in ['A','Ep','Ey','Cyy','Cpy','Cpp','Vy','Vsig','m_u','s_u']})
wv, bv, info = camlib.vm_weights(W, R, 'vm')
print("eig(Ch) smallest:", np.sort(np.linalg.eigvalsh(info['Ch']))[:5], " eig(Cs) smallest:", np.sort(np.linalg.eigvalsh(info['Cs']))[:5])
print("vm gains:", np.diag(info['T']))
camlib.save_candidate(W, wv, bv, '/work/cand2_vm.npz')
wl, bl = camlib.compose_conv1(W, A, np.repeat(R['Ep'],15), np.repeat(R['Ey'],15)); camlib.save_candidate(W, wl, bl, '/work/cand2_lmmse.npz')
old = np.load('/work/cand_vm.npz')
print("cand_vm (old numerics) vs cand2_vm: rel diff conv1_w %.3f, max |db| %.3f" % (np.linalg.norm(old['conv1_w']-wv)/np.linalg.norm(wv), np.abs(old['conv1_b']-bv).max()))
