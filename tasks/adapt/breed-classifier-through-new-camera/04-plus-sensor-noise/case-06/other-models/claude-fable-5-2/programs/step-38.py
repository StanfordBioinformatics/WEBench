# WHY: add the gamma-linearisation gain error (relative slope variance per unit/tap, from the camera equation under the model's conditional pixel distribution) as a signal-proportional disturbance in the Wiener design; write tone-only diagnostic TcE to compare with Tc (same inputs as pass 11)
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def linearise4' not in txt:
    open('/work/camlib3.py','a').write(r'''
def linearise4(W, mdl, ngrid=1201, bias_shift=None):
    """As linearise2 (exact Gaussian-model activity-conditional density) and also returns eps2 = relative variance of the local gamma slope g'(x)/abar."""
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    if bias_shift is not None: mu_z = mu_z + bias_shift
    chan = mdl['chan']; s2 = np.diag(mdl['CUU']) + mdl['sn2'][chan]; s = np.sqrt(s2); m = mdl['m_u'][chan]
    tau = -mu_z/sig_z
    rho = np.clip((mdl['CUP'] @ w.T).T/(sig_z[:,None]*s[None,:]), -0.999, 0.999)
    abar = np.zeros((32,45)); dY = np.zeros((32,45)); mX = np.zeros((32,45)); eps2 = np.zeros((32,45))
    sn = np.sqrt(mdl['sn2'])
    for c in range(3):
        lo = max(-1.98, -mdl['lim'][c] - 3*sn[c]); hi = min(2.0, mdl['lim'][c] + 3*sn[c])
        xs = np.linspace(lo, hi, ngrid); gy = gamma_fwd(xs, mdl['gam'][c])
        gp = mdl['gam'][c]*(1 + xs/2)**(mdl['gam'][c]-1)
        ks = np.where(chan == c)[0]
        t = (xs[None,None,:] - m[None,ks,None])/s[None,ks,None]
        pdf = np.exp(-0.5*t**2)*norm.cdf((rho[:,ks,None]*t - tau[:,None,None])/np.sqrt(1 - rho[:,ks,None]**2))
        pdf /= pdf.sum(-1, keepdims=True)
        EX = (pdf*xs).sum(-1); EY = (pdf*gy).sum(-1)
        VX = (pdf*(xs[None,None,:]-EX[...,None])**2).sum(-1); CXY = (pdf*(xs[None,None,:]-EX[...,None])*(gy[None,None,:]-EY[...,None])).sum(-1)
        a = CXY/VX
        abar[:,ks] = a; dY[:,ks] = EY; mX[:,ks] = EX
        eps2[:,ks] = (pdf*(gp[None,None,:] - a[...,None])**2).sum(-1)/a**2
    return dict(abar=abar, dY=dY, mX=mX, rho=rho, eps2=eps2)

def cov_E(CUU, eps):
    """Covariance of the signal-proportional gain error: (D_eps Hc) CUU (Hc D_eps), Hc = per-channel centring over the 15 taps, common gain fluctuation."""
    H = np.kron(np.eye(3), np.eye(15) - np.ones((15,15))/15.0)
    A = eps[:,None]*H
    return A @ CUU @ A.T

def q_general(W, mdl, lin=None, use_E=False, n_eff=1.0, twoband=True, CUU=None, CUP=None, noise=True):
    """Per-unit Wiener filters in x_v space with optional gain-error covariance; band-wise rescaling by 1/(g+(1-g)/n_eff) (n_eff=None -> unit coherent gain, 1 -> MMSE)."""
    w = np.asarray(W['conv1_w']).reshape(32,3,15)
    CUU = mdl['CUU'] if CUU is None else CUU; CUP = mdl['CUP'] if CUP is None else CUP
    N = np.diag(mdl['sn2'][mdl['chan']]) if noise else np.zeros((45,45))
    wf = w.reshape(32,45)
    wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = wf - wdc
    out = np.zeros((32,45)); vE = np.zeros(32)
    for o in range(32):
        CE = cov_E(CUU, np.sqrt(lin['eps2'][o])) if use_E else np.zeros((45,45))
        CVV = CUU + CE + N
        parts = (wdc[o], wac[o]) if twoband else (wf[o],)
        for part in parts:
            q = np.linalg.solve(CVV, CUP @ part)
            g = (q @ CUP @ part)/(part @ mdl['CPP'] @ part)
            k = 1.0/g if n_eff is None else 1.0/(g + (1-g)/n_eff)
            out[o] += q*k
        vE[o] = out[o] @ CE @ out[o]
    return out, vE

def finish2(W, mdl, q, lin, vE=None, delta_k=1.0):
    w, b, mu_z, sig_z = unit_stats(W, mdl)
    m = mdl['m_u'][mdl['chan']]
    Wn = q/lin['abar']
    bn = mu_z + (q*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
    v_sig = np.einsum('oi,ij,oj->o', q, mdl['CUU'], q) + (0 if vE is None else vE)
    v_noise = (q**2*mdl['sn2'][mdl['chan']][None,:]).sum(1)
    g = np.einsum('oi,io->o', q, mdl['CUP'] @ w.T)/sig_z**2
    dl = np.zeros(32)
    if delta_k is not None:
        dl = np.array([delta_mm3(mu_z[o], sig_z[o]**2, v_sig[o], v_noise[o], k=delta_k) for o in range(32)])
    return dict(w=Wn.reshape(32,3,3,5), b=bn + dl, g=g, v_sig=v_sig, v_noise=v_noise, sig_z=sig_z, delta=dl)
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise4(W, mdl)
print("eps (relative std of gamma slope) per unit, mean over R/G/B taps:")
print(" R", np.sqrt(lin['eps2'][:,:15].mean(1))); print(" G", np.sqrt(lin['eps2'][:,15:30].mean(1))); print(" B", np.sqrt(lin['eps2'][:,30:].mean(1)))
# tone-only model: no blur, no noise
Rwin = mdl['CPP'][:15,:15]/mdl['Ccol'][0,0]
G = mdl['G']; CUUnb = np.kron(G @ mdl['Ccol'] @ G.T, Rwin); CUPnb = np.kron(G @ mdl['Ccol'], Rwin)
q0, _ = L.q_general(W, mdl, lin, use_E=False, n_eff=1.0, twoband=False, CUU=CUUnb + 1e-9*np.eye(45), CUP=CUPnb, noise=False)
w = np.asarray(W['conv1_w']).reshape(32,3,15)
qexact = np.einsum('ock,cd->odk', w, np.linalg.inv(G)).reshape(32,45)
print("check: no-E tone-only Wiener equals exact colour inverse: max diff", np.abs(q0-qexact).max())
qE, vE = L.q_general(W, mdl, lin, use_E=True, n_eff=1.0, twoband=False, CUU=CUUnb, CUP=CUPnb, noise=False)
def chan_norm(q): return np.sqrt((q.reshape(32,3,15)**2).sum(2))
print("per-channel filter norms (R,G,B), exact inverse vs with gain-error term, for units 0,1,3,5,12,20,25:")
for o in (0,1,3,5,12,20,25): print("  unit %2d exact %s  E %s" % (o, chan_norm(qexact)[o], chan_norm(qE)[o]))
b = np.asarray(W['conv1_b']); m = mdl['m_u'][mdl['chan']]; mu_z = b + w.sum(2) @ mdl['mu_p']
Wt = qE/lin['abar']; bt = mu_z + (qE*((lin['mX'] - m[None,:]) - lin['dY']/lin['abar'])).sum(1)
L.save_cand(W, '/work/cand_TcE.npz', conv1_w=Wt.reshape(32,3,3,5), conv1_b=bt)
# model-expected relative errors (tone-only): signal mismatch + gain-error term
sz2 = np.einsum('oi,ij,oj->o', w.reshape(32,45), mdl['CPP'], w.reshape(32,45))
for nm, q in [('exact', qexact), ('E', qE)]:
    mis = np.einsum('oi,ij,oj->o', q, CUUnb, q) - 2*np.einsum('oi,io->o', q, CUPnb @ w.reshape(32,45).T) + sz2
    ge = np.array([q[o] @ L.cov_E(CUUnb, np.sqrt(lin['eps2'][o])) @ q[o] for o in range(32)])
    print("%-6s mean rel colour-mismatch %.4f  mean rel gain-error %.4f" % (nm, (mis/sz2).mean(), (ge/sz2).mean()))
print("saved TcE")
