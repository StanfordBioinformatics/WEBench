# WHY: analyze returned outputs: how the excess of the unit-wise max over the true pair maximum (C3 logit - max(z_a,z_b)) behaves when the class is the source's merged decision versus when it is not (analysis of EXECUTE results only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C0 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C3 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
absd2 = np.stack([np.abs(Zs[:, a] - Zs[:, b]) for a, b in pairs], 1)/2
d_lse = lse.argmax(1)
slack = C3 - mx
U2 = C3 - C0
win = np.zeros_like(slack, bool); win[np.arange(64), d_lse] = True
print("%-11s n_win  slack|win  slack|not   U/2|win  U/2|not   |D|/2|win |D|/2|not" % "class")
for c in range(10):
    w = win[:, c]
    f = lambda x: (x[w, c].mean() if w.any() else np.nan, x[~w, c].mean())
    print("%-11s %4d   %7.2f   %7.2f   %7.2f  %7.2f   %7.2f  %7.2f" % (cn[c], w.sum(), *f(slack), *f(U2), *f(absd2)))
print("overall: slack|win %.2f (std %.2f)  slack|not %.2f (std %.2f)" % (slack[win].mean(), slack[win].std(), slack[~win].mean(), slack[~win].std()))
# top-2 by source max-merge: slack of winner vs runner-up
o = np.argsort(-mx, 1)
print("slack of max-merge winner minus slack of runner-up: mean %.2f std %.2f" % ((slack[np.arange(64), o[:, 0]] - slack[np.arange(64), o[:, 1]]).mean(), (slack[np.arange(64), o[:, 0]] - slack[np.arange(64), o[:, 1]]).std()))
for i in [23, 26, 42, 59, 3, 40, 39, 52]:
    print("probe %2d: class2 |D|/2=%.2f U/2=%.2f slack=%.2f | LSE winner %s: its slack %.2f | all slacks:" % (i, absd2[i, 2], U2[i, 2], slack[i, 2], cn[d_lse[i]], slack[i, d_lse[i]]), slack[i])
# mean fc1 activation level on these scenes (summary statistic)
Hh = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__fc1'][5:] for p in range(2, 8)], 0)[:64]
print("scene probes: mean fc1 activation %.3f, mean L1 norm %.1f, L2 norm %.2f; per-probe L1 min %.1f max %.1f" % (Hh.mean(), Hh.sum(1).mean(), np.linalg.norm(Hh, axis=1).mean(), Hh.sum(1).min(), Hh.sum(1).max()))
print("corr(slack averaged over classes, fc1 L1 norm) = %.2f" % np.corrcoef(slack.mean(1), Hh.sum(1))[0, 1])
