# WHY: (1) check whether tone errors concentrate on images with many extreme pixels; (2) write Tc3 = tone-only diagnostic with a broader stated pixel marginal (75% Gaussian + 25% uniform), U2n4d = band-wise gain 1/(g+(1-g)/4) + mean-preserving bias; (3) prepare 48 fresh synthetic photographs / camera images for validation
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def linearise3' not in txt:
    open('/work/camlib3.py','a').write(r'''
def linearise3(W, mdl, eps=0.25, ngrid=1201, bias_shift=None):
    """Activity-conditional linearisation with base pixel marginal (1-eps) N(m,s^2) + eps Uniform(range); P(active|x) from the linear-Gaussian model."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if bias_shift is not None: mu_z = mu_z + bias_shift
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-2.0, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        base = np.exp(-0.5*t**2); base = base/base.sum(-1, keepdims=True)
        base = (1-eps)*base + eps/ngrid
        pdf = base*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        abar[:,ks] = CXY/VX; dY[:,ks] = EY; mX[:,ks] = EX
    return dict(abar=abar, dY=dY, mX=mX, rho=rho)

def q_twoband_n(W, mdl, n_eff=None):
    """Band-wise (per-channel DC part / AC part) Wiener filters rescaled by 1/(g+(1-g)/n_eff); n_eff=None -> unit coherent gain."""
    w = np.asarray(W['conv1_w']).reshape(32,3,15)
    wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = w.reshape(32,45) - wdc
    CVV = mdl['CUU'] + np.diag(mdl['sn2'][mdl['chan']])
    out = np.zeros((32,45))
    for part in (wdc, wac):
        q = np.linalg.solve(CVV, mdl['CUP'] @ part.T).T
        g = np.einsum('oi,io->o', q, mdl['CUP'] @ part.T)/np.einsum('oi,ij,oj->o', part, mdl['CPP'], part)
        k = 1.0/g if n_eff is None else 1.0/(g + (1-g)/n_eff)
        out += q*k[:,None]
    return out
''')
import camlib3 as L, synth as S
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
src = out(1)
def cen(d): return d - d.mean(1, keepdims=True)
P = np.load('/work/photos.npy'); Y = np.load('/work/camimgs.npy')
lum = P[:16].mean(1)
print("per-image: frac<0.12, frac>0.88, mean lum | Tc err | tone_reg err | U2d err")
eT = np.sqrt((cen(out(11)-src)**2).mean(1)); eR = np.sqrt((cen(out(2)-src)**2).mean(1)); eU = np.sqrt((cen(out(16)-src)**2).mean(1))
fd = (lum<0.12).mean((1,2)); fb = (lum>0.88).mean((1,2))
for i in range(16): print("%2d  dark %.2f bright %.2f mean %.2f | %.3f | %.3f | %.3f" % (i, fd[i], fb[i], lum[i].mean(), eT[i], eR[i], eU[i]))
print("corr(Tc err, dark+bright frac) = %.3f ; corr(tone_reg err, dark+bright) = %.3f" % (np.corrcoef(eT, fd+fb)[0,1], np.corrcoef(eR, fd+fb)[0,1]))
mdl = L.model(W)
lin_s = L.linearise2(W, mdl); lin_b = L.linearise3(W, mdl, eps=0.25)
print("abar G-taps mean per unit: gaussian base", lin_s['abar'][:,15:30].mean(1)); print("                           broad base   ", lin_b['abar'][:,15:30].mean(1))
# Tc3: tone-only with broad base
w = np.asarray(W['conv1_w']).reshape(32,3,15); b = np.asarray(W['conv1_b'])
q = np.einsum('ock,cd->odk', w, np.linalg.inv(mdl['G'])).reshape(32,45)
m = mdl['m_u'][mdl['chan']]; mu_z = b + w.sum(2) @ mdl['mu_p']
Wt = q/lin_b['abar']; bt = mu_z + (q*((lin_b['mX'] - m[None,:]) - lin_b['dY']/lin_b['abar'])).sum(1)
L.save_cand(W, '/work/cand_Tc3.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
# U2n4d
q4 = L.q_twoband_n(W, mdl, n_eff=4.0); d4 = L.finish(W, mdl, q4, lin_s, delta_k=1.0)
L.save_cand(W, '/work/cand_U2n4d.npz', conv1_w=d4['w'], conv1_b=d4['b'])
print("U2n4d coherent gain", d4['g']); print("U2n4d delta", d4['delta'])
# validation inputs: photographs 16..63
for a in (16, 32, 48):
    np.save('/work/in_photo_%d_%d.npy' % (a, a+16), (P[a:a+16]-0.5)/0.25)
    np.save('/work/in_cam_%d_%d.npy' % (a, a+16), (Y[a:a+16]-0.5)/0.25)
print("saved")
