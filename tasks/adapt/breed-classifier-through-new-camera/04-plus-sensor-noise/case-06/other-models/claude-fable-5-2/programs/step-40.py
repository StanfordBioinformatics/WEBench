# WHY: quantify TcE vs Tc (tone-only), and write full-pipeline candidates with the gain-error term in the Wiener design (E4d, E1d, EUd), all with band-wise rescaling and mean-preserving bias shift
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1); top = src.argmax(1)
for nm, i in [('Tc', 11), ('Tc3 broad', 17), ('TcE gain-err', 22), ('tone_reg', 2)]:
    o = out(i); d = o - src
    print("%-13s agree %2d/16 rmsCentred %.3f  per-image %s" % (nm, (o.argmax(1)==top).sum(), np.sqrt((cen(d)**2).mean()), np.sqrt((cen(d)**2).mean(1))))
print("corr Tc vs TcE errors: %.3f" % np.corrcoef(cen(out(11)-src).ravel(), cen(out(22)-src).ravel())[0,1])
mdl = L.model(W); lin = L.linearise4(W, mdl)
sz2 = L.unit_stats(W, mdl)[3]**2
for tag, n_eff in [('E4d', 4.0), ('E1d', 1.0), ('EUd', None)]:
    q, vE = L.q_general(W, mdl, lin, use_E=True, n_eff=n_eff, twoband=True)
    d = L.finish2(W, mdl, q, lin, vE=vE, delta_k=1.0)
    L.save_cand(W, '/work/cand_%s.npz' % tag, conv1_w=d['w'], conv1_b=d['b'])
    print(tag, "coherent gain", d['g']); print(tag, "noise/sig2", d['v_noise']/sz2); print(tag, "gain-err var/sig2", vE/sz2); print(tag, "delta", d['delta'], "max|w|", np.abs(d['w']).max())
# reference: same without E for comparison of noise levels
q, vE = L.q_general(W, mdl, lin, use_E=False, n_eff=4.0, twoband=True); d = L.finish2(W, mdl, q, lin, vE=None, delta_k=1.0)
print("U2n4d(ref) noise/sig2", d['v_noise']/sz2)
ge = np.array([q[o] @ L.cov_E(mdl['CUU'], np.sqrt(lin['eps2'][o])) @ q[o] for o in range(32)])
print("U2n4d(ref) gain-err var/sig2", ge/sz2)
