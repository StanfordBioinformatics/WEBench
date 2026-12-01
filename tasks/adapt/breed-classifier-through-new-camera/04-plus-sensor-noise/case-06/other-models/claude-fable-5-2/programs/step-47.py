# WHY: quantify TcR vs Tc (tone-only) and write full-pipeline candidates M1dR / M2dR = canonical-mode Wiener (n_eff 1 / 2) with the per-unit gamma-fit residual covariance included, conditional linearisation, mean-preserving bias
import numpy as np, sys
sys.path.insert(0,'/work')
txt = open('/work/camlib3.py').read()
if 'def q_modes_unit' not in txt:
    open('/work/camlib3.py','a').write(r'''
def q_modes_unit(W, mdl, n_eff, sR=None):
    """Per-unit canonical-mode Wiener filter with incoherent weight 1/n_eff; disturbance covariance = sensor noise + (optional) gamma-fit residual cov_R."""
    w = np.asarray(W['conv1_w']).reshape(32,45)
    CPP = mdl['CPP']; CPV = mdl['CUP'].T; N = np.diag(mdl['sn2'][mdl['chan']])
    Ph, Pih = _msqrt(CPP)
    out = np.zeros((32,45)); vR = np.zeros(32)
    for o in range(32):
        CR = cov_R(mdl['CUU'], sR[o]) if sR is not None else np.zeros((45,45))
        Vh, Vih = _msqrt(mdl['CUU'] + CR + N)
        A, sv, Bt = np.linalg.svd(Pih @ CPV @ Vih)
        rho = np.clip(sv, 0, 1); h = 1.0/(rho**2 + (1 - rho**2)/n_eff)
        R = Ph @ (A*(rho*h)) @ Bt @ Vih
        out[o] = w[o] @ R
        vR[o] = out[o] @ CR @ out[o]
    return out, vR
''')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1); top = src.argmax(1)
for nm, i in [('Tc', 11), ('TcE', 22), ('TcR', 25)]:
    o = out(i); d = o - src
    print("%-5s agree %2d/16 rmsCentred %.3f  per-image %s" % (nm, (o.argmax(1)==top).sum(), np.sqrt((cen(d)**2).mean()), np.sqrt((cen(d)**2).mean(1))))
print("corr Tc vs TcR errors: %.3f" % np.corrcoef(cen(out(11)-src).ravel(), cen(out(25)-src).ravel())[0,1])
mdl = L.model(W); lin = L.linearise5(W, mdl)
q0, _ = L.q_modes_unit(W, mdl, 1.0, None); print("check per-unit n_eff=1 without residual equals Wiener:", np.abs(q0 - L.wiener_q(W, mdl, 1.0)).max())
sz2 = L.unit_stats(W, mdl)[3]**2
for tag, n_eff in [('M1dR', 1.0), ('M2dR', 2.0)]:
    q, vR = L.q_modes_unit(W, mdl, n_eff, lin['sR'])
    d = L.finish2(W, mdl, q, lin, vE=vR, delta_k=1.0)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'])
    print(tag, "coherent gain", d['g']); print(tag, "noise/sig2", d['v_noise']/sz2); print(tag, "residual var/sig2", vR/sz2); print(tag, "delta", d['delta'], "max|w|", np.abs(d['w']).max())
