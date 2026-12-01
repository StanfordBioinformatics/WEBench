# WHY: write pre-stated candidates: U = max-SINR Wiener shape (true noise level) rescaled to unit coherent gain (unbiased-MMSE), Ud = U + bias lowered to preserve the model-expected rectified output, and Tc2 = tone-only diagnostic with the exact (skew-normal) activity-conditional density for the gamma linearisation
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def linearise2' not in txt:
    open('/work/camlib3.py','a').write(r'''
def linearise2(W, mdl, ngrid=1201, base_var='blur'):
    """Exact Gaussian-model conditional density of x_v at a tap given the unit is active: p(x) ~ N(x;m,s^2) * Phi((rho*(x-m)/s - tau)/sqrt(1-rho^2))."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = (mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:])
    rho = np.clip(rho, -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-2.0, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        abar[:,ks] = CXY/VX; dY[:,ks] = EY; mX[:,ks] = EX
    return dict(abar=abar, dY=dY, mX=mX, rho=rho)

def delta_mm2(mu, v_coh, v_int, v_noise, k=1.0, nq=200):
    """Bias shift d with E_s Psi(mu+d, s^2 (v_coh+v_int) + v_noise) = E_s Psi(mu, s^2 v_coh), s^2 ~ Gamma(k,1/k) (k large = Gaussian)."""
    from scipy.stats import gamma
    from scipy.optimize import brentq
    qs = gamma.ppf((np.arange(nq)+0.5)/nq, k, scale=1.0/k)
    target = Psi(mu, np.maximum(qs*v_coh, 1e-12)).mean()
    f = lambda d: Psi(mu + d, qs*(v_coh+v_int) + v_noise).mean() - target
    lo = -10*np.sqrt(v_noise+v_coh+v_int)-abs(mu)
    return brentq(f, lo, -lo)

def design_u(W, mdl, lin, lam=1.0, unbias=True, delta_k=None):
    """Wiener shape with noise weight lam, rescaled to unit coherent gain (E[zhat|z]=z under the model) if unbias; optional mean-preserving bias shift."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    q = wiener_q(W, mdl, lam)
    g = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2        # coherent gain Cov(zhat,z)/Var(z)
    if unbias: q = q/g[:,None]
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q); v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)
    g2 = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2
    v_int = np.maximum(v_sig - g2**2*sig_z**2, 0.0)
    dl = np.zeros(32)
    if delta_k is not None:
        dl = np.array([delta_mm2(mu_z[o], sig_z[o]**2, v_int[o], v_noise[o], k=delta_k) for o in range(32)])
    return dict(w=Wn.reshape(32,3,3,5), b=bn + dl, q=q, g=g, g_after=g2, v_sig=v_sig, v_noise=v_noise, v_int=v_int, sig_z=sig_z, mu_z=mu_z, delta=dl)
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W)
lin_c = L.linearise(W, mdl, cond=True); lin_s = L.linearise2(W, mdl)
print("abar G-taps (mean per unit): moment-matched vs skew-exact")
print(lin_c['abar'][:,15:30].mean(1)); print(lin_s['abar'][:,15:30].mean(1))
U = L.design_u(W, mdl, lin_c, lam=1.0, unbias=True)
Ud = L.design_u(W, mdl, lin_c, lam=1.0, unbias=True, delta_k=1.0)
print("coherent gain g of the MMSE design per unit:", U['g'])
print("after unbiasing: interference var / sig_z^2:", U['v_int']/U['sig_z']**2)
print("after unbiasing: noise var / sig_z^2:      ", U['v_noise']/U['sig_z']**2)
print("delta (k=1):", Ud['delta'])
L.save_cand(W, '/work/cand_U.npz', conv1_w=U['w'], conv1_b=U['b'])
L.save_cand(W, '/work/cand_Ud.npz', conv1_w=Ud['w'], conv1_b=Ud['b'])
# for reference: coherent gains of the lambda designs already tested
for lam in (0.3, 0.1):
    d = L.design_u(W, mdl, lin_c, lam=lam, unbias=False); print("lambda %.1f coherent gain:" % lam, d['g'])
# tone-only diagnostic with skew-exact conditional linearisation
w = np.asarray(W['conv1_w']).reshape(32,3,15); b = np.asarray(W['conv1_b'])
q = np.einsum('ock,cd->odk', w, np.linalg.inv(mdl['G'])).reshape(32,45)
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.sum(2) @ mdl['mu_p']
Wt = q/lin_s['abar']; bt = mu_z + (q*((lin_s['mX'] - m[None,:]) - lin_s['dY']/lin_s['abar'])).sum(1)
L.save_cand(W, '/work/cand_Tc2.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
print("saved U, Ud, Tc2; max|w| U", np.abs(U['w']).max())
